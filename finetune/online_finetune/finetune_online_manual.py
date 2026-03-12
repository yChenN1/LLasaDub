import math
import os
import random
import sys
from dataclasses import dataclass, fields
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import transformers
import wandb
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    get_scheduler,
)

from tts_online_dataset_genshin import WaveDataset, pad_audio_batch


def freeze_model(model):
    for _, param in model.named_parameters():
        param.requires_grad = False


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_dataclass_from_dict(dc_cls, raw):
    keys = {f.name for f in fields(dc_cls)}
    kwargs = {k: v for k, v in raw.items() if k in keys}
    return dc_cls(**kwargs)


class llm_with_codec_model(PreTrainedModel):
    def __init__(self, config, llm: nn.Module, encoder: nn.Module, tokenizer=None):
        super().__init__(config)
        self.config = config
        self.llm = llm
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.ignore_index = -100
        self.base_num = 128256 + 8

    def get_speech_token(self, input_waveform, input_features):
        with torch.no_grad():
            speech_tokens = self.encoder.encode_batch_feats(
                input_waveform=input_waveform,
                input_features=input_features,
            )
        if speech_tokens.dim() == 3 and speech_tokens.size(1) == 1:
            speech_tokens = speech_tokens.squeeze(1)
        return speech_tokens

    @torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    def forward(self, **batch):
        padded_audios = batch["padded_audios"]
        padded_feats = batch["padded_feat_list"]
        audio_length = batch["audio_length"]
        text_tokens = batch["text_tokens"]
        text_length = batch["text_length"]

        batch_size = padded_audios.size(0)
        text_length_list = text_length.tolist()
        all_text_tokens = []
        for i in range(batch_size):
            all_text_tokens.append(text_tokens[i, :text_length_list[i]].tolist())

        speech_tokens_all = self.get_speech_token(
            input_waveform=padded_audios,
            input_features=padded_feats,
        )

        speech_gen_start_id = self.tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_START|>")
        speech_gen_end_id = self.tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_END|>")
        audio_length_list = audio_length.tolist()

        processed_speech_tokens = []
        for i in range(batch_size):
            valid_length = audio_length_list[i]
            tokens = (speech_tokens_all[i, :valid_length] + self.base_num).tolist()
            tokens = [speech_gen_start_id] + tokens + [speech_gen_end_id]
            processed_speech_tokens.append(tokens)

        max_total_length = 2048
        combined_tokens = []
        for text_tok, speech_tok in zip(all_text_tokens, processed_speech_tokens):
            combined = text_tok + speech_tok
            if len(combined) > max_total_length:
                combined = combined[:max_total_length]
            else:
                combined += [self.tokenizer.pad_token_id] * (max_total_length - len(combined))
            combined_tokens.append(combined)

        input_ids = torch.tensor(combined_tokens, dtype=torch.long, device=padded_audios.device)
        labels = input_ids.clone()
        for i, t_len in enumerate(text_length_list):
            labels[i, :t_len] = self.ignore_index
        labels[input_ids == self.tokenizer.pad_token_id] = self.ignore_index

        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
        return self.llm(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    def freeze_encoder(self):
        freeze_model(self.encoder)

    def state_dict(self, *args, **kwargs):
        return self.llm.state_dict(*args, **kwargs)

    def save_pretrained(self, save_directory, **kwargs):
        self.llm.save_pretrained(save_directory, **kwargs)


@dataclass
class ModelArguments:
    llm_model_name_or_path: str = "HKUSTAudio/Llasa-1B-Multilingual"
    cache_dir: Optional[str] = None


@dataclass
class DataArguments:
    saved_dataset_path: str = "/aifs4su/data/zheny/opensource/local_data160/genshin_filter"
    test_size: float = 0.005
    data_path: Optional[str] = None


@dataclass
class TrainArguments:
    output_dir: str = "./outputs"
    seed: int = 42
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 3
    eval_steps: int = 5000
    save_steps: int = 5000
    bf16: bool = True
    dataloader_num_workers: int = 4
    dataloader_prefetch_factor: int = 4
    report_to: Optional[str] = None
    run_name: Optional[str] = None
    gradient_checkpointing: bool = False
    model_max_length: int = 2048


def move_batch_to_device(batch, device):
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


@torch.no_grad()
def evaluate(model, eval_loader, device):
    model.eval()
    losses = []
    for batch in eval_loader:
        batch = move_batch_to_device(batch, device)
        outputs = model(**batch)
        losses.append(outputs.loss.item())
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def save_checkpoint(model, tokenizer, output_dir, step):
    ckpt_dir = os.path.join(output_dir, f"checkpoint-{step}")
    os.makedirs(ckpt_dir, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)


def load_args():
    if len(sys.argv) > 1 and sys.argv[1].endswith(".json"):
        cfg_path = os.path.abspath(sys.argv[1])
    else:
        cfg_path = os.path.abspath("config.json")

    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = transformers.utils.json.load(f)

    model_args = load_dataclass_from_dict(ModelArguments, raw)
    data_args = load_dataclass_from_dict(DataArguments, raw)
    train_args = load_dataclass_from_dict(TrainArguments, raw)
    return model_args, data_args, train_args


def main():
    model_args, data_args, train_args = load_args()
    set_seed(train_args.seed)
    os.makedirs(train_args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_wandb = train_args.report_to == "wandb"
    if use_wandb:
        wandb.init(project="llm_tts", config={**vars(model_args), **vars(data_args), **vars(train_args)}, name=train_args.run_name)

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.llm_model_name_or_path,
        model_max_length=train_args.model_max_length,
        padding_side="right",
        cache_dir=model_args.cache_dir,
    )
    tokenizer.pad_token = tokenizer.eos_token

    llm = AutoModelForCausalLM.from_pretrained(
        model_args.llm_model_name_or_path,
        torch_dtype="auto",
        cache_dir=model_args.cache_dir,
    )
    if train_args.gradient_checkpointing:
        llm.gradient_checkpointing_enable()

    config = AutoConfig.from_pretrained(model_args.llm_model_name_or_path)
    from xcodec2.modeling_xcodec2 import XCodec2Model

    codec_model = XCodec2Model.from_pretrained("HKUSTAudio/xcodec2")

    dataset = load_from_disk(data_args.saved_dataset_path)
    split = dataset.train_test_split(test_size=data_args.test_size, seed=train_args.seed)
    train_dataset = WaveDataset(split["train"], sampling_rate=16000, tokenizer=tokenizer)
    eval_dataset = WaveDataset(split["test"], sampling_rate=16000, tokenizer=tokenizer)

    loader_kwargs = {
        "num_workers": train_args.dataloader_num_workers,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": pad_audio_batch,
    }
    if train_args.dataloader_num_workers > 0:
        loader_kwargs["prefetch_factor"] = train_args.dataloader_prefetch_factor

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_args.per_device_train_batch_size,
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=train_args.per_device_eval_batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    model = llm_with_codec_model(config, llm, codec_model, tokenizer).to(device)
    model.freeze_encoder()

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=train_args.learning_rate,
        betas=(train_args.adam_beta1, train_args.adam_beta2),
        eps=train_args.adam_epsilon,
        weight_decay=train_args.weight_decay,
    )

    grad_accum = max(1, train_args.gradient_accumulation_steps)
    update_steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    max_train_steps = update_steps_per_epoch * train_args.num_train_epochs
    warmup_steps = int(max_train_steps * train_args.warmup_ratio)

    scheduler = get_scheduler(
        train_args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max_train_steps,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    running_loss = 0.0
    running_count = 0

    for epoch in range(train_args.num_train_epochs):
        for local_step, batch in enumerate(train_loader, start=1):
            batch = move_batch_to_device(batch, device)
            outputs = model(**batch)
            loss = outputs.loss

            (loss / grad_accum).backward()
            running_loss += loss.item()
            running_count += 1

            if local_step % grad_accum != 0:
                continue

            if train_args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_args.max_grad_norm)

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % train_args.logging_steps == 0:
                avg_loss = running_loss / max(1, running_count)
                lr = scheduler.get_last_lr()[0]
                print(f"epoch={epoch + 1} step={global_step} loss={avg_loss:.4f} lr={lr:.6e}")
                if use_wandb:
                    wandb.log({"train/loss": avg_loss, "train/lr": lr, "step": global_step})
                running_loss = 0.0
                running_count = 0

            if train_args.eval_steps > 0 and global_step % train_args.eval_steps == 0:
                eval_loss = evaluate(model, eval_loader, device)
                print(f"[eval] step={global_step} eval_loss={eval_loss:.4f}")
                if use_wandb:
                    wandb.log({"eval/loss": eval_loss, "step": global_step})

            if train_args.save_steps > 0 and global_step % train_args.save_steps == 0:
                save_checkpoint(model, tokenizer, train_args.output_dir, global_step)

    model.save_pretrained(train_args.output_dir)
    tokenizer.save_pretrained(train_args.output_dir)
    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
