import json
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
from torchaudio.transforms import Resample
from torch.utils.data import DataLoader
from transformers import AutoFeatureExtractor


class WaveDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        filelist_path,
        sampling_rate,
        tokenizer,
        audio_norm_scale: float = 1.0,
        root_dir: str = "",
        max_audio_duration: float = 41.0,
    ):
        self.filelist_path = filelist_path
        self.sampling_rate = sampling_rate
        self.audio_norm_scale = audio_norm_scale
        self.hop_length = 320
        self.root_dir = root_dir
        self.feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
        self.tokenizer = tokenizer
        self.max_audio_frames = int(max_audio_duration * self.sampling_rate)
        self.data = self.read_filelist(self.filelist_path)

    def read_filelist(self, filelist_path):
        with Path(filelist_path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data

    def load_audio(self, audio_path):
        audio, sr = sf.read(audio_path)
        return audio, sr

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        transcription = item["text"]
        audio_array, sr = self.load_audio(item["audio_path"])
        if audio_array.ndim == 1:
            audio = torch.tensor(audio_array, dtype=torch.float).unsqueeze(0)
        else:
            audio = torch.tensor(audio_array, dtype=torch.float)

        if sr != self.sampling_rate:
            audio = Resample(sr, self.sampling_rate)(audio)

        if self.audio_norm_scale < 1.0:
            audio = audio * self.audio_norm_scale

        if audio.shape[1] > self.max_audio_frames:
            audio = audio[:, :self.max_audio_frames]

        audio_pad = F.pad(audio, (160, 160))
        feat = self.feature_extractor(
            audio_pad,
            sampling_rate=self.sampling_rate,
            return_tensors="pt",
        ).data["input_features"]

        audio_length = int(audio.shape[1] / self.hop_length)
        text_with_special = f"<|TEXT_UNDERSTANDING_START|>{transcription}<|TEXT_UNDERSTANDING_END|>"
        chat = [
            {"role": "user", "content": "Convert the text to speech:" + text_with_special},
            {"role": "assistant", "content": ""}
        ]

        text_tokens = self.tokenizer.apply_chat_template(chat, tokenize=True, continue_final_message=True)
        text_tokens = torch.tensor(text_tokens, dtype=torch.long)
        text_length = text_tokens.size(0)

        return audio, feat, audio_length, text_tokens, text_length


def pad_audio_batch(batch):
    audio_list, feat_list, audio_length_list, text_tokens_list, text_length_list = zip(*batch)

    max_length_feat = max(feat.shape[1] for feat in feat_list)
    max_length = max_length_feat * 320
    padded_audios = []
    for audio in audio_list:
        padding = max_length - audio.shape[1]
        if padding > 0:
            padded_audio = F.pad(audio, (0, padding), mode="constant", value=0)
        else:
            padded_audio = audio[:, :max_length]
        padded_audios.append(padded_audio)
    padded_audios = torch.stack(padded_audios)

    padded_feat_list = []
    for feat in feat_list:
        padding = max_length_feat - feat.shape[1]
        padded_feat = F.pad(feat, (0, 0, 0, padding), mode="constant", value=0)
        padded_feat_list.append(padded_feat)
    padded_feat_list = torch.stack(padded_feat_list)

    max_text_len = max(t.size(0) for t in text_tokens_list)
    padded_text_tokens = []
    for t in text_tokens_list:
        pad_len = max_text_len - t.size(0)
        if pad_len > 0:
            t_padded = F.pad(t, (0, pad_len), value=0)
        else:
            t_padded = t
        padded_text_tokens.append(t_padded)
    padded_text_tokens = torch.stack(padded_text_tokens)

    return {
        "padded_audios": padded_audios,
        "padded_feat_list": padded_feat_list,
        "audio_length": torch.tensor(audio_length_list, dtype=torch.long),
        "text_tokens": padded_text_tokens,
        "text_length": torch.tensor(text_length_list, dtype=torch.long),
        "return_loss": True,
    }


if __name__ == "__main__":
    from tqdm import tqdm
    from transformers import AutoTokenizer

    train_data_path = "/scratch/u5ge/yuncy.u5ge/LipRD/dataset/lrs3_vox_train_with_video_feature_audio.json"
    tokenizer = AutoTokenizer.from_pretrained(
        "HKUSTAudio/Llasa-1B",
        model_max_length=2048,
        padding_side="right",
    )
    train_dataset = WaveDataset(train_data_path, sampling_rate=16000, tokenizer=tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=pad_audio_batch)
    for batch in tqdm(train_loader):
        _ = batch["padded_audios"]
