import torch
import torch.nn.functional as F

from finetune_online_manual import llm_with_codec_model


class llm_with_internal_loss(llm_with_codec_model):
    """
    Minimal extension for internal-LLM optimization:
    - keeps token CE loss
    - exposes hidden states
    - adds an auxiliary hidden-state regularization term
    """

    def __init__(self, *args, internal_loss_weight: float = 0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self.internal_loss_weight = internal_loss_weight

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

        outputs = self.llm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True,
            return_dict=True,
        )

        ce_loss = outputs.loss
        last_hidden = outputs.hidden_states[-1]
        # Example internal objective: keep hidden-state norm stable.
        target_norm = 1.0
        hidden_norm = last_hidden.norm(dim=-1)
        internal_loss = F.mse_loss(hidden_norm, torch.full_like(hidden_norm, target_norm))

        total_loss = ce_loss + self.internal_loss_weight * internal_loss
        outputs.loss = total_loss
        outputs.ce_loss = ce_loss.detach()
        outputs.internal_loss = internal_loss.detach()
        return outputs

