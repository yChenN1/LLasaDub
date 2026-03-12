import json
import logging
import os
from pathlib import Path
from typing import Optional, Union

import pandas as pd
import torch
from torch.utils.data.dataset import Dataset
from torchvision.transforms import v2

from torio.io import StreamingMediaDecoder


local_rank = int(os.environ['LOCAL_RANK']) if 'LOCAL_RANK' in os.environ else 0

log = logging.getLogger()

_CLIP_SIZE = 384
_CLIP_FPS = 8.0

_SYNC_SIZE = 224
_SYNC_FPS = 25.0
_MAX_SYNC_FRAMES = 500


class VGGSound(Dataset):

    def __init__(
        self,
        root: Union[str, Path],
        *,
        tsv_path: Union[str, Path] = 'sets/vgg3-train.tsv',
        json_path: Optional[Union[str, Path]] = None,
        json_split: Optional[str] = None,
        duration_sec: Optional[float] = None,
        use_clip_video: bool = False,
    ):
        self.root = Path(root)
        self.use_clip_video = use_clip_video

        self.videos = []
        if json_path is not None:
            with open(json_path, 'r') as f:
                records = json.load(f)

            total_records = len(records)
            skipped_records = 0
            parsed_items = []
            for record in records:
                if json_split is not None and record.get('split') != json_split:
                    continue

                video_path = Path(record['video_path'])
                if not video_path.is_file():
                    skipped_records += 1
                    continue

                video_id = record.get('id')
                if video_id is None:
                    video_id = video_path.with_suffix('').as_posix()
                parsed_items.append({'id': str(video_id), 'video_path': video_path})

            if len(parsed_items) > 0:
                common_root = Path(os.path.commonpath([str(x['video_path']) for x in parsed_items]))
            else:
                common_root = Path('.')

            for item in parsed_items:
                rel_path = item['video_path'].relative_to(common_root)
                self.videos.append({
                    'id': item['id'],
                    'video_path': item['video_path'],
                    'rel_path': rel_path,
                })

            if local_rank == 0:
                log.info(f'{len(self.videos)} videos loaded from {json_path}')
                log.info(f'{skipped_records} missing videos skipped from manifest')
                log.info(f'{total_records} records parsed in manifest')
        else:
            videos = sorted(os.listdir(self.root))
            videos = set([Path(v).stem for v in videos])  # remove extensions
            missing_videos = []

            # read the tsv for subset information
            df_list = pd.read_csv(tsv_path, sep='\t', dtype={'id': str}).to_dict('records')
            for record in df_list:
                id = record['id']
                if id in videos:
                    self.videos.append({
                        'id': id,
                        'video_path': self.root / (id + '.mp4'),
                        'rel_path': Path(id + '.mp4'),
                    })
                else:
                    missing_videos.append(id)

            if local_rank == 0:
                log.info(f'{len(videos)} videos found in {root}')
                log.info(f'{len(self.videos)} videos found in {tsv_path}')
                log.info(f'{len(missing_videos)} videos missing in {root}')

        self.duration_sec = duration_sec

        if self.duration_sec is None:
            self.sync_expected_length = None
            self.clip_expected_length = None
        else:
            self.sync_expected_length = int(_SYNC_FPS * self.duration_sec)
            if self.use_clip_video:
                self.clip_expected_length = int(_CLIP_FPS * self.duration_sec)
            else:
                self.clip_expected_length = None

        if self.use_clip_video:
            self.clip_transform = v2.Compose([
                v2.Resize((_CLIP_SIZE, _CLIP_SIZE), interpolation=v2.InterpolationMode.BICUBIC),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
            ])
        else:
            self.clip_transform = None

        self.sync_transform = v2.Compose([
            v2.Resize(_SYNC_SIZE, interpolation=v2.InterpolationMode.BICUBIC),
            v2.CenterCrop(_SYNC_SIZE),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def sample(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.videos[idx]
        video_id = item['id']
        video_path = item['video_path']
        rel_path = item['rel_path']

        reader = StreamingMediaDecoder(video_path)
        if self.use_clip_video:
            reader.add_basic_video_stream(
                frames_per_chunk=(
                    int((_MAX_SYNC_FRAMES + 1) * _CLIP_FPS / _SYNC_FPS) + 1
                    if self.duration_sec is None
                    else int(_CLIP_FPS * self.duration_sec)
                ),
                frame_rate=_CLIP_FPS,
                format='rgb24',
            )
        reader.add_basic_video_stream(
            frames_per_chunk=(_MAX_SYNC_FRAMES + 1) if self.duration_sec is None else int(_SYNC_FPS * self.duration_sec),
            frame_rate=_SYNC_FPS,
            format='rgb24',
        )

        reader.fill_buffer()
        data_chunk = reader.pop_chunks()

        if self.use_clip_video:
            clip_chunk = data_chunk[0]
            sync_chunk = data_chunk[1]
        else:
            clip_chunk = None
            sync_chunk = data_chunk[0]

        if self.use_clip_video:
            if clip_chunk is None:
                raise RuntimeError(f'CLIP video returned None {video_id}')
            if self.clip_expected_length is not None and clip_chunk.shape[0] < self.clip_expected_length:
                raise RuntimeError(
                    f'CLIP video too short {video_id}, expected {self.clip_expected_length}, got {clip_chunk.shape[0]}'
                )

        if sync_chunk is None:
            raise RuntimeError(f'Sync video returned None {video_id}')
        if self.duration_sec is None and sync_chunk.shape[0] > _MAX_SYNC_FRAMES:
            raise RuntimeError(f'Sync video too long {video_id}, got {sync_chunk.shape[0]} > {_MAX_SYNC_FRAMES}')
        if self.sync_expected_length is not None and sync_chunk.shape[0] < self.sync_expected_length:
            raise RuntimeError(
                f'Sync video too short {video_id}, expected {self.sync_expected_length}, got {sync_chunk.shape[0]}'
            )

        # truncate the video
        if self.use_clip_video:
            if self.clip_expected_length is not None:
                clip_chunk = clip_chunk[:self.clip_expected_length]
                if clip_chunk.shape[0] != self.clip_expected_length:
                    raise RuntimeError(f'CLIP video wrong length {video_id}, '
                                       f'expected {self.clip_expected_length}, '
                                       f'got {clip_chunk.shape[0]}')
            clip_chunk = self.clip_transform(clip_chunk)

        if self.sync_expected_length is not None:
            sync_chunk = sync_chunk[:self.sync_expected_length]
            if sync_chunk.shape[0] != self.sync_expected_length:
                raise RuntimeError(f'Sync video wrong length {video_id}, '
                                   f'expected {self.sync_expected_length}, '
                                   f'got {sync_chunk.shape[0]}')
        sync_chunk = self.sync_transform(sync_chunk)

        data = {'id': video_id, 'video_rel_path': str(rel_path), 'sync_video': sync_chunk}
        if self.use_clip_video:
            data['clip_video'] = clip_chunk

        return data

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        try:
            return self.sample(idx)
        except Exception as e:
            log.error(f'Error loading video {self.videos[idx]["id"]}: {e}')
            return None

    def __len__(self):
        return len(self.videos)
