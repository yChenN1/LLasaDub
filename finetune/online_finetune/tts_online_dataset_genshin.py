import os
import json
import torch
import soundfile as sf
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, AutoFeatureExtractor
from torchaudio.transforms import Resample
from torch.utils.data import Dataset
import numpy as np
from torch.utils.data import DataLoader


# Adapt the dataset to the new format
class WaveDataset(torch.utils.data.Dataset):
    def __init__(self, filelist_path, sampling_rate, tokenizer, audio_norm_scale: float = 1.0, root_dir: str = "", max_audio_duration: float = 41.0):
        """
        data: A list of data entries, each containing 'audio', 'transcription', 'speaker', etc.
        tokenizer: A tokenizer used to convert text into tokens.
        max_audio_duration: Maximum audio duration in seconds (default: 41 seconds).
        """
        self.filelist_path = filelist_path
        self.sampling_rate = sampling_rate
        self.audio_norm_scale = audio_norm_scale
        self.hop_length = 320
        self.root_dir = root_dir
        self.feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
        self.tokenizer = tokenizer
        self.max_audio_frames = int(max_audio_duration * self.sampling_rate)  # Maximum number of frames for the given max duration
        self.data = self.read_filelist(self.filelist_path)
        self.sample_lengths = self._load_or_build_sample_lengths()

    def read_filelist(self, filelist_path):
        with Path(filelist_path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data

    def load_audio(self, audio_path):
        audio, sr = sf.read(audio_path)   
        return audio, sr

    def _get_length_cache_path(self):
        filelist_path = Path(self.filelist_path)
        cache_name = f"{filelist_path.stem}.sf_audio_lengths.sr{self.sampling_rate}.json"
        return filelist_path.with_name(cache_name)

    def _load_or_build_sample_lengths(self):
        cache_path = self._get_length_cache_path()
        if cache_path.is_file():
            with cache_path.open("r", encoding="utf-8") as f:
                cache = json.load(f)
            lengths = cache.get("sample_lengths")
            if isinstance(lengths, list) and len(lengths) == len(self.data):
                return lengths

        sample_lengths = []
        for item in self.data:
            info = sf.info(item["audio_path"])
            num_frames = int(info.frames)
            if int(info.samplerate) != self.sampling_rate:
                num_frames = int(round(num_frames * self.sampling_rate / int(info.samplerate)))
            num_frames = min(num_frames, self.max_audio_frames)
            sample_lengths.append(max(num_frames, 1))

        with cache_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "filelist_path": str(self.filelist_path),
                    "sampling_rate": self.sampling_rate,
                    "max_audio_frames": self.max_audio_frames,
                    "sample_lengths": sample_lengths,
                },
                f,
                ensure_ascii=False,
            )
        return sample_lengths
    
    def load_video_feature(self, video_feature_path):
        video_feature = torch.load(video_feature_path)
        return video_feature

    def __len__(self):
        # Each record corresponds to one sample
        return len(self.data)
    
    def __getitem__(self, index):
        item = self.data[index]
        transcription = item['text']
        video_feature = self.load_video_feature(item['video_feature_path'])['sync_features']
        audio_array, sr = self.load_audio(item['audio_path'])
        if audio_array.ndim == 1:
            audio = torch.tensor(audio_array, dtype=torch.float).unsqueeze(0)
        else:
            audio = torch.tensor(audio_array, dtype=torch.float)
        
        # Resample if needed
        if sr != self.sampling_rate:
            audio = Resample(sr, self.sampling_rate)(audio)
        
        if self.audio_norm_scale < 1.0:
            audio = audio * self.audio_norm_scale
        
        # Trim or pad audio to the max duration
        audio_length_in_frames = audio.shape[1]
        if audio_length_in_frames > self.max_audio_frames:
            audio = audio[:, :self.max_audio_frames]  # Trim audio to the max allowed length
        # elif audio_length_in_frames < self.max_audio_frames:
        #     padding = self.max_audio_frames - audio_length_in_frames
        #     audio = F.pad(audio, (0, padding), mode='constant', value=0)  # Pad audio to the max allowed length
        
        # Pad 160 samples on both ends
        audio_pad = F.pad(audio, (160, 160))
        
        # Extract features
        feat = self.feature_extractor(
            audio_pad,
            sampling_rate=self.sampling_rate,
            return_tensors="pt"
        ).data["input_features"]
        
        # Calculate audio length in frames
        audio_length = int(audio.shape[1] / self.hop_length)
        
        # Prepare the text for tokenization
        text_with_special = f"<|TEXT_UNDERSTANDING_START|>{transcription}<|TEXT_UNDERSTANDING_END|>"
        chat = [
            {
                "role": "user",
                "content": (
                    "Generate speech for the following text synchronized with the lip movements in the video.\n\n"
                    f"Text: {text_with_special}"
                )
            },
            {"role": "assistant", "content": ""}
        ]
        text_tokens = self.tokenizer.apply_chat_template(chat, tokenize=True, continue_final_message=True)
        text_tokens = torch.tensor(text_tokens, dtype=torch.long)
        text_length = text_tokens.size(0)
        
        # Return all the data
        return audio, feat, audio_length, text_tokens, text_length, video_feature

def pad_audio_batch(batch):
    audio_list, feat_list, audio_length_list, text_tokens_list, text_length_list, video_feature_list = zip(*batch)
    
    # Pad audio
    max_length_feat = max(feat.shape[1] for feat in feat_list)
    max_length = max_length_feat * 320
    padded_audios = []
    for audio in audio_list:
        padding = max_length - audio.shape[1]
        if padding > 0:
            padded_audio = F.pad(audio, (0, padding), mode='constant', value=0)
        else:
            padded_audio = audio[:, :max_length]
        padded_audios.append(padded_audio)
    padded_audios = torch.stack(padded_audios)
    
    # Pad features
    padded_feat_list = []
    for feat in feat_list:
        padding = max_length_feat - feat.shape[1]
        padded_feat = F.pad(feat, (0, 0, 0, padding), mode='constant', value=0)
        padded_feat_list.append(padded_feat)
    padded_feat_list = torch.stack(padded_feat_list)
    
    # Pad text tokens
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
    
    # Convert lengths to tensors
    audio_length_tensor = torch.tensor(audio_length_list, dtype=torch.long)
    text_length_tensor = torch.tensor(text_length_list, dtype=torch.long)
 
    return {
        "padded_audios": padded_audios,
        "padded_feat_list": padded_feat_list,
        "audio_length": audio_length_tensor,
        "text_tokens": padded_text_tokens,
        "text_length": text_length_tensor,
        "video_feature_list": video_feature_list,
        "return_loss": True
    }

 

if __name__ == '__main__':
    from tqdm import tqdm 
    from transformers import AutoTokenizer

    train_data_path = '/scratch/u5ge/yuncy.u5ge/LipRD/dataset/lrs3_vox_train_with_video_feature_audio.json'
    eval_data_path = '/scratch/u5ge/yuncy.u5ge/LipRD/dataset/lrs3_vox_test_with_video_feature_audio.json'

    tokenizer = AutoTokenizer.from_pretrained(
        'HKUSTAudio/Llasa-1B',
        model_max_length=2048,
        padding_side="right"
    )
    train_dataset = WaveDataset(train_data_path, sampling_rate=16000, tokenizer=tokenizer)
    test_dataset = WaveDataset(eval_data_path, sampling_rate=16000, tokenizer=tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=pad_audio_batch)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, collate_fn=pad_audio_batch)

    for batch in tqdm(train_loader):
        padded_audios = batch["padded_audios"]
        padded_feat_list = batch["padded_feat_list"]
        audio_length = batch["audio_length"]
        text_tokens = batch["text_tokens"]
        text_length = batch["text_length"]
        video_feature_list = batch["video_feature_list"]
