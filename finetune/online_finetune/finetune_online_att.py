import os
import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List
from datasets import load_dataset
from torch.utils.data import DataLoader, Sampler
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    HfArgumentParser,
    PreTrainedModel
)
import transformers
import wandb
from datasets import load_from_disk
def freeze_model(model):
    for name, param in model.named_parameters():
        param.requires_grad = False

from tts_online_dataset_genshin import WaveDataset, pad_audio_batch

sys.path.append('/home/u5ge/yuncy.u5ge/code/LLaSA_training/xcodec2')
from vq_process import extract_vq_code_for_offline_training as Codec_model
from vq_process import reconstruct_from_vq_code as Codec_reconstruct_model


class BucketBatchSampler(Sampler):
    def __init__(
        self,
        lengths,
        batch_size,
        drop_last=False,
        shuffle=True,
        bucket_size_multiplier=50,
        num_replicas=1,
        rank=0,
    ):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.bucket_size = max(batch_size * bucket_size_multiplier, batch_size)
        self.num_replicas = num_replicas
        self.rank = rank

    def __iter__(self):
        indices = torch.randperm(len(self.lengths)).tolist() if self.shuffle else list(range(len(self.lengths)))
        global_batches = []

        for start in range(0, len(indices), self.bucket_size):
            bucket = indices[start:start + self.bucket_size]
            bucket.sort(key=lambda idx: self.lengths[idx])

            for batch_start in range(0, len(bucket), self.batch_size):
                batch = bucket[batch_start:batch_start + self.batch_size]
                if len(batch) == self.batch_size or (len(batch) > 0 and not self.drop_last):
                    global_batches.append(batch)

        if self.shuffle:
            order = torch.randperm(len(global_batches)).tolist()
            global_batches = [global_batches[i] for i in order]

        rank_batches = global_batches[self.rank::self.num_replicas]
        for batch in rank_batches:
            yield batch

    def __len__(self):
        total_batches = len(self.lengths) // self.batch_size if self.drop_last else (len(self.lengths) + self.batch_size - 1) // self.batch_size
        return (total_batches + self.num_replicas - 1) // self.num_replicas


class BucketTrainer(Trainer):
    def get_train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self.data_collator
        batch_sampler = BucketBatchSampler(
            lengths=train_dataset.sample_lengths,
            batch_size=self._train_batch_size,
            drop_last=self.args.dataloader_drop_last,
            shuffle=True,
            num_replicas=self.args.world_size,
            rank=self.args.process_index,
        )

        return DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            persistent_workers=self.args.dataloader_persistent_workers,
        )


class llm_with_codec_model(PreTrainedModel):
    video_proj_filename = "video_cond_proj.bin"

    def __init__(self, config, llm: nn.Module, encoder: nn.Module, tokenizer=None):
        """
        Parameters:
          - config: Model configuration object (should contain or specify the llm's name/path)
          - llm: Causal language model (e.g., AutoModelForCausalLM) used to predict speech tokens
          - encoder: Speech codec model (must implement encode_batch_feats(input_waveform, input_features))
          - tokenizer: Tokenizer
        """
        super().__init__(config)
        self.config = config
        self.llm = llm
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.ignore_index = -100
        self.base_num = 128256 + 8  # length of llama tokenizer + 8 new special tokens
        self.video_cond_proj = nn.Linear(768, llm.config.hidden_size)
    
    def get_speech_token(self, input_waveform, input_features):
        """
        Extract speech token sequence using the encoder.
        It is assumed that encoder.encode_batch_feats returns a tensor whose shape could be (B, 1, seq_len) or (B, seq_len).
        If the returned shape is (B, 1, seq_len), squeeze out the 1st dimension.
        """
        with torch.no_grad():
            speech_tokens = self.encoder(
                input_waveform=input_waveform,
                input_features=input_features
            )
        if speech_tokens.dim() == 3 and speech_tokens.size(1) == 1:
            speech_tokens = speech_tokens.squeeze(1)
        return speech_tokens 


    @staticmethod
    def build_mask(text_len, video_len, speech_len, max_total_length, dtype, device=None):
        neg = torch.finfo(dtype).min
        mask = torch.full((max_total_length, max_total_length), neg, dtype=dtype, device=device)

        remaining = max_total_length
        text_keep = min(text_len, remaining)
        remaining -= text_keep
        video_keep = min(video_len, remaining)
        remaining -= video_keep
        has_speech_start = remaining > 0
        if has_speech_start:
            remaining -= 1
        speech_keep = min(speech_len, remaining)
        remaining -= speech_keep
        has_speech_end = remaining > 0

        v0 = text_keep
        ss = v0 + video_keep
        s0 = ss + int(has_speech_start)
        se = s0 + speech_keep

        if text_keep > 0:
            text_block = mask[:text_keep, :text_keep]
            text_block[torch.tril(torch.ones((text_keep, text_keep), dtype=torch.bool, device=device))] = 0
            mask[:text_keep, :text_keep] = text_block

        if video_keep > 0:
            mask[v0:v0 + video_keep, :text_keep] = 0
            video_block = mask[v0:v0 + video_keep, v0:v0 + video_keep]
            video_block[torch.eye(video_keep, dtype=torch.bool, device=device)] = 0
            mask[v0:v0 + video_keep, v0:v0 + video_keep] = video_block

        if has_speech_start:
            mask[ss, :text_keep] = 0
            mask[ss, ss] = 0

        if speech_keep > 0:
            mask[s0:se, :text_keep] = 0
            mask[s0:se, ss] = 0

            speech_block = mask[s0:se, s0:se]
            speech_block[torch.tril(torch.ones((speech_keep, speech_keep), dtype=torch.bool, device=device))] = 0
            mask[s0:se, s0:se] = speech_block

            aligned_block = mask[s0:se, v0:v0 + video_keep]
            aligned_block[torch.eye(speech_keep, video_keep, dtype=torch.bool, device=device)] = 0
            mask[s0:se, v0:v0 + video_keep] = aligned_block

        if has_speech_end:
            mask[se, :text_keep] = 0
            if has_speech_start:
                mask[se, ss] = 0
            mask[se, s0:se] = 0
            mask[se, se] = 0

        return mask.unsqueeze(0)


    @torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    def forward(self, **batch):
        """
        Forward pass implementing the TTS training procedure:
          1. The dataset returns a tokenized text prompt (key "text_tokens") along with its actual length ("text_length").
          2. Use the encoder to extract speech tokens, then truncate based on "audio_length", and add 
             <|SPEECH_GENERATION_START|> and <|SPEECH_GENERATION_END|> tokens at the beginning and end.
          3. For each sample, concatenate the text tokens (only the valid portion) with the processed speech tokens.
             If the total length is less than 2048, pad; otherwise, truncate to 2048.
          4. Construct labels: set the text portion (the first text_len tokens) to ignore_index so that only the speech token part contributes to the loss.
        """
        # Retrieve tensors from the batch
        padded_audios = batch["padded_audios"]         # Tensor, shape (B, 1, T)
        padded_feats = batch["padded_feat_list"]         # Tensor, shape (B, 1, frames, feat_dim)
        audio_length = batch["audio_length"]             # Tensor, shape (B,)
        text_tokens = batch["text_tokens"]               # Tensor, shape (B, L_text_padded)
        text_length = batch["text_length"]               # Tensor, shape (B,)
        video_feature_list = batch["video_feature_list"]

        batch_size = padded_audios.size(0)
        # For the text prompt, extract the actual token list for each sample
        text_length_list = text_length.tolist()
        all_text_tokens = []
        for i in range(batch_size):
            tokens = text_tokens[i, :text_length_list[i]].tolist()
            all_text_tokens.append(tokens)
        
        # Use the encoder to extract the speech token sequence
        speech_tokens_all = self.get_speech_token(
            input_waveform=padded_audios,
            input_features=padded_feats
        )  # Expected shape: (B, seq_len)
        
        processed_speech_tokens = []
        # Get special token ids for speech generation
        speech_gen_start_id = self.tokenizer.convert_tokens_to_ids('<|SPEECH_GENERATION_START|>')
        speech_gen_end_id   = self.tokenizer.convert_tokens_to_ids('<|SPEECH_GENERATION_END|>')
        audio_length_list = audio_length.tolist()
        for i in range(batch_size):
            valid_length = audio_length_list[i]
            # Extract the valid part of the speech tokens and convert to list
            tokens = speech_tokens_all[i, :valid_length] + self.base_num
            tokens = tokens.tolist()
            # Add special tokens at the beginning and end
            tokens = [speech_gen_start_id] + tokens + [speech_gen_end_id]
            processed_speech_tokens.append(tokens)

            # upsample the sync features to match the audio
            video_feature = video_feature_list[i]
            if video_feature.dim() != 2:
                raise ValueError(f"Expected video feature shape [T, D], got {tuple(video_feature.shape)}")
            video_feature = video_feature.to(padded_audios.device).float()
            video_feature = video_feature.transpose(0, 1).unsqueeze(0)  # [1, D, T]
            video_feature = F.interpolate(video_feature, size=valid_length, mode='nearest-exact')
            video_feature = video_feature.squeeze(0).transpose(0, 1)  # [valid_length, D]
            video_feature_list[i] = video_feature

        # Concatenate the text tokens and the processed speech tokens for each sample, ensuring a fixed length of 2048
        combined_tokens = []
        masks = []
        max_total_length = 2048
        mask_dtype = self.llm.model.embed_tokens.weight.dtype
        for text_tok, video_feature, speech_tok in zip(all_text_tokens, video_feature_list, processed_speech_tokens):
            video_placeholders = [self.tokenizer.pad_token_id] * video_feature.shape[0]
            combined = text_tok + video_placeholders + speech_tok
            if len(combined) > max_total_length:
                combined = combined[:max_total_length]
            else:
                pad_len = max_total_length - len(combined)
                combined = combined + [self.tokenizer.pad_token_id] * pad_len    
            combined_tokens.append(combined)
            mask = self.build_mask(
                len(text_tok),
                video_feature.shape[0],
                max(len(speech_tok) - 2, 0),
                max_total_length=max_total_length,
                dtype=mask_dtype,
                device=padded_audios.device,
            )
            masks.append(mask)

        input_ids = torch.tensor(combined_tokens, dtype=torch.long, device=padded_audios.device)
        masks = torch.stack(masks, dim=0)
        
        # Construct labels: set the text portion (the first t_len tokens) to ignore_index, keeping the speech tokens unchanged
        labels = input_ids.clone()
        for i, t_len in enumerate(text_length_list):
            labels[i, :t_len] = self.ignore_index
        labels[input_ids == self.tokenizer.pad_token_id] = self.ignore_index

        inputs_embeds = self.llm.model.embed_tokens(input_ids)
        
        # Replace the placeholder video token embeddings with projected video features.
        for i in range(batch_size):
            text_len = int(text_length_list[i])
            if text_len >= max_total_length:
                continue
            video_len = min(int(video_feature_list[i].shape[0]), max_total_length - text_len)
            if video_len <= 0:
                continue
            video_start = text_len
            video_end = video_start + video_len
            video_embed = self.video_cond_proj(video_feature_list[i][:video_len].to(inputs_embeds.dtype))
            inputs_embeds[i, video_start:video_end, :] = video_embed

        outputs = self.llm(inputs_embeds=inputs_embeds, attention_mask=masks, labels=labels)
        # outputs = self.llm(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        return outputs

    def freeze_encoder(self):
        freeze_model(self.encoder)        

    # Save only the trainable LLM branch plus the extra video projection layer.
    def state_dict(self, *args, **kwargs):
        state_dict = self.llm.state_dict(*args, **kwargs)
        state_dict.update(
            {
                f"video_cond_proj.{name}": value
                for name, value in self.video_cond_proj.state_dict().items()
            }
        )
        return state_dict

    def save_pretrained(self, save_directory, state_dict=None, **kwargs):
        os.makedirs(save_directory, exist_ok=True)
        if state_dict is None:
            state_dict = self.state_dict()

        llm_state_dict = {
            name: value
            for name, value in state_dict.items()
            if not name.startswith("video_cond_proj.")
        }
        video_proj_state = {
            name.replace("video_cond_proj.", "", 1): value
            for name, value in state_dict.items()
            if name.startswith("video_cond_proj.")
        }

        self.llm.save_pretrained(save_directory, state_dict=llm_state_dict, **kwargs)
        torch.save(video_proj_state, os.path.join(save_directory, self.video_proj_filename))

############################################
# Arguments and Main Function
############################################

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
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, CustomTrainingArguments))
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
        padding_side="right"
    )
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_args.llm_model_name_or_path,
        torch_dtype='auto',
        cache_dir=model_args.cache_dir,
    )
    config = transformers.AutoConfig.from_pretrained(model_args.llm_model_name_or_path)
    device_id = int(os.getenv('LOCAL_RANK', 0))
    device = torch.device(f'cuda:{device_id}' if torch.cuda.is_available() else 'cpu')
    

    # training data file path
    train_data_path = data_args.train_data_path
    eval_data_path = data_args.eval_data_path
  
    # Instantiate custom dataset (pass in tokenizer for prompt construction and tokenization)
    train_dataset = WaveDataset(train_data_path, sampling_rate=16000, tokenizer=tokenizer)
    test_dataset = WaveDataset(eval_data_path, sampling_rate=16000, tokenizer=tokenizer)
    
    lwc_model = llm_with_codec_model(config, model, Codec_model, tokenizer)
    video_proj_path = os.path.join(model_args.llm_model_name_or_path, llm_with_codec_model.video_proj_filename)
    if os.path.isfile(video_proj_path):
        video_proj_state = torch.load(video_proj_path, map_location="cpu")
        lwc_model.video_cond_proj.load_state_dict(video_proj_state)
        print(f"Loaded video projection weights from {video_proj_path}")
    lwc_model = lwc_model.to(device)
    # lwc_model.freeze_encoder()
    
    trainer = BucketTrainer(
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
