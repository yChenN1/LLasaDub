import os
import sys
import json
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import transformers
import wandb
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    PreTrainedModel,
    Trainer,
    TrainingArguments,
)

from tts_text_only_dataset import WaveDataset, pad_audio_batch

sys.path.append("/home/u5ge/yuncy.u5ge/code/LLaSA_training/xcodec2")
from vq_process import extract_vq_code_for_offline_training as Codec_model
from vq_process import reconstruct_from_vq_code as codec_decoder


def freeze_model(model):
    for _, param in model.named_parameters():
        param.requires_grad = False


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
            speech_tokens = self.encoder(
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

        processed_speech_tokens = []
        speech_gen_start_id = self.tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_START|>")
        speech_gen_end_id = self.tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_END|>")
        audio_length_list = audio_length.tolist()
        for i in range(batch_size):
            valid_length = audio_length_list[i]
            tokens = speech_tokens_all[i, :valid_length] + self.base_num
            tokens = tokens.tolist()
            tokens = [speech_gen_start_id] + tokens + [speech_gen_end_id]
            processed_speech_tokens.append(tokens)

        combined_tokens = []
        max_total_length = 2048
        for text_tok, speech_tok in zip(all_text_tokens, processed_speech_tokens):
            combined = text_tok + speech_tok
            if len(combined) > max_total_length:
                combined = combined[:max_total_length]
            else:
                combined = combined + [self.tokenizer.pad_token_id] * (max_total_length - len(combined))
            combined_tokens.append(combined)

        input_ids = torch.tensor(combined_tokens, dtype=torch.long, device=padded_audios.device)

        labels = input_ids.clone()
        for i, t_len in enumerate(text_length_list):
            labels[i, :t_len] = self.ignore_index
        labels[input_ids == self.tokenizer.pad_token_id] = self.ignore_index
        __import__("ipdb").set_trace()

        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
        inputs_embeds = self.llm.model.embed_tokens(input_ids)
        outputs = self.llm(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels)
        return outputs

    def freeze_encoder(self):
        freeze_model(self.encoder)

    def state_dict(self, *args, **kwargs):
        return self.llm.state_dict(*args, **kwargs)

    def save_pretrained(self, save_directory, state_dict=None, **kwargs):
        os.makedirs(save_directory, exist_ok=True)
        if state_dict is None:
            state_dict = self.state_dict()
        self.llm.save_pretrained(save_directory, state_dict=state_dict, **kwargs)

    # using for test audio reconstructed from logits
    def generate_audio_from_logits(self, input_ids, outputs, sampling_rate=16000):
        import soundfile as sf
        beg_pos = torch.where(input_ids == 128260)[1]
        end_pos = torch.where(input_ids == 128261)[1]
        for i in range(input_ids.shape[0]):
            beg = beg_pos[i] + 1
            end = end_pos[i]
            speech_tokens = input_ids[i, beg:end] - 128256 - 8
            wav = codec_decoder(speech_tokens)
            sf.write(f"wav_{i}.wav", wav, sampling_rate)

            
        with torch.no_grad():
            logits = outputs[1]
            pred_ids = logits.argmax(-1)
            ids = self.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        
        def extract_speech_ids(speech_tokens_str):
            speech_ids = []
            for token_str in speech_tokens_str:
                if token_str.startswith('<|s_') and token_str.endswith('|>'):
                    num_str = token_str[4:-2]

                    num = int(num_str)
                    speech_ids.append(num)
                else:
                    print(f"Unexpected token: {token_str}")
            return speech_ids
        
        speech_ids = extract_speech_ids(ids)
        audio = self.encoder.decode(torch.tensor(speech_ids, dtype=torch.long))
        
        return audio, sampling_rate


@dataclass
class ModelArguments:
    llm_model_name_or_path: Optional[str] = field(default="HKUSTAudio/Llasa-1B")
    cache_dir: Optional[str] = field(default=None, metadata={"help": "Cache directory for the model."})


@dataclass
class DataArguments:
    train_data_path: str = field(default=None, metadata={"help": "Root path to the training data."})
    eval_data_path: str = field(default=None, metadata={"help": "Root path to the evaluation data."})


@dataclass
class CustomTrainingArguments(TrainingArguments):
    optim: str = field(default="adamw_torch_fused")
    model_max_length: int = field(default=2048, metadata={"help": "Maximum sequence length"})
    logging_steps: int = field(default=100, metadata={"help": "Log every X updates"})
    report_to: Optional[str] = field(default=None, metadata={"help": "Integration to report results."})
    run_name: Optional[str] = field(default=None, metadata={"help": "The name of the run for logging."})
    resume_from_checkpoint: Optional[str] = field(default=None, metadata={"help": "Checkpoint path to resume Trainer state from."})
    gradient_checkpointing: bool = field(default=True)
    lr_scheduler_type: str = field(default="cosine", metadata={"help": "Learning rate scheduler type"})
    eval_strategy: str = field(default="steps", metadata={"help": "Evaluation strategy"})
    eval_steps: int = field(default=1000, metadata={"help": "Evaluate every X steps"})


def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, CustomTrainingArguments))
    if len(sys.argv) > 1:
        if sys.argv[1].endswith(".json"):
            model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
        else:
            model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    else:
        default_config_file = "config.json"
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(default_config_file))

    is_main_process = training_args.local_rank in [-1, 0]
    if training_args.report_to == "wandb" and is_main_process:
        wandb_project = os.getenv("WANDB_PROJECT", "lladub-online-finetune")
        wandb.init(project=wandb_project, config=training_args.to_sanitized_dict(), name=training_args.run_name)

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.llm_model_name_or_path,
        model_max_length=training_args.model_max_length,
        padding_side="right",
    )
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_args.llm_model_name_or_path,
        torch_dtype="auto",
        cache_dir=model_args.cache_dir,
    )
    config = transformers.AutoConfig.from_pretrained(model_args.llm_model_name_or_path)
    device_id = int(os.getenv("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")

    train_dataset = WaveDataset(data_args.train_data_path, sampling_rate=16000, tokenizer=tokenizer)
    test_dataset = WaveDataset(data_args.eval_data_path, sampling_rate=16000, tokenizer=tokenizer)

    lwc_model = llm_with_codec_model(config, model, Codec_model, tokenizer).to(device)

    trainer = Trainer(
        model=lwc_model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=pad_audio_batch,
    )

    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    main()
