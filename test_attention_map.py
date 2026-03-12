# import torch
# from transformers import AutoModelForCausalLM, AutoTokenizer

# model_name = "HKUSTAudio/Llasa-1B"
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForCausalLM.from_pretrained(model_name)


import torch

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
MAX_LEN = 20

# texts = ["hello world"]
# enc = tokenizer(texts, return_tensors="pt", padding=True)
# input_ids = enc["input_ids"]

# B, L = input_ids.shape
# dtype = model.dtype
# device = input_ids.device

# # 先构造“全部不可见”
# mask = torch.full(
#     (B, 1, L, L),
#     fill_value=torch.finfo(dtype).min,
#     dtype=dtype,
#     device=device,
# )
# # 构造输入的 embedding
# text_embeds = torch.rand(5, 5, model.config.hidden_size, dtype=dtype, device=device)
# audio_embeds = torch.rand(5, 10, model.config.hidden_size, dtype=dtype, device=device)
# visual_embeds = torch.rand(5, 10, model.config.hidden_size, dtype=dtype, device=device)

# input_embeds = model.get_input_embeddings()(input_ids)
# # 例子：只允许看自己和前面两个 token（局部 causal）

mask = build_mask(
    text_len=3,
    video_len=5,
    speech_len=5,
    max_total_length=MAX_LEN,
    dtype=torch.float32,
)
__import__('ipdb').set_trace()

print(mask[0])


# outputs = model(
#     inputs_embeds=input_embeds,
#     attention_mask=mask,
#     labels=input_ids,
# )
# loss = outputs.loss
# loss.backward()
