# torchrun --nproc_per_node=1 extract_video_training_latent.py   --latent_dir /scratch/u5ge/yuncy.u5ge/LipRD/video_latents


import logging
import os
from argparse import ArgumentParser
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as distributed
from torch.utils.data import DataLoader, default_collate
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from vgg_sound import VGGSound
from features_utils import FeaturesUtils

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
local_rank = int(os.environ['LOCAL_RANK']) if 'LOCAL_RANK' in os.environ else 0
world_size = int(os.environ['WORLD_SIZE']) if 'WORLD_SIZE' in os.environ else 1

DURATION_SEC = None
USE_CLIP_VIDEO = False

synchformer_ckpt = '/scratch/u5ge/yuncy.u5ge/checkpoints/synchformer_vfeat_extractor.pth'

# per-GPU
BATCH_SIZE = 1
NUM_WORKERS = 8

log = logging.getLogger()
log.setLevel(logging.INFO)

# uncomment the train/test/val sets to extract latents for them
data_cfg = {
    'train': {
        'json_path': '/scratch/u5ge/yuncy.u5ge/LipRD/dataset/lrs3_vox_test.json',
        'json_split': 'trainval',
    },
}


def error_avoidance_collate(batch):
    batch = list(filter(lambda x: x is not None, batch))
    if len(batch) == 0:
        return None
    return default_collate(batch)


def distributed_setup():
    distributed.init_process_group(backend="nccl", timeout=timedelta(hours=1))
    log.info(f'Initialized: local_rank={local_rank}, world_size={world_size}')
    return local_rank, world_size


def setup_dataset(split: str):
    cfg = data_cfg[split]
    if 'json_path' in cfg:
        dataset = VGGSound(
            '.',
            json_path=cfg['json_path'],
            json_split=cfg.get('json_split'),
            duration_sec=DURATION_SEC,
            use_clip_video=USE_CLIP_VIDEO,
        )
    else:
        dataset = VGGSound(
            cfg['root'],
            tsv_path=cfg['subset_name'],
            duration_sec=DURATION_SEC,
            use_clip_video=USE_CLIP_VIDEO,
        )
    sampler = DistributedSampler(dataset, rank=local_rank, shuffle=False)
    loader = DataLoader(dataset,
                        batch_size=BATCH_SIZE,
                        num_workers=NUM_WORKERS,
                        sampler=sampler,
                        drop_last=False,
                        collate_fn=error_avoidance_collate)

    return dataset, loader


@torch.inference_mode()
def extract():
    # initial setup
    distributed_setup()

    parser = ArgumentParser()
    parser.add_argument('--latent_dir',
                        type=Path,
                        default='./training/example_output/video-latents')
    args = parser.parse_args()

    latent_dir = args.latent_dir

    # cuda setup
    torch.cuda.set_device(local_rank)
    feature_extractor = FeaturesUtils(enable_conditions=True,
                                      synchformer_ckpt=synchformer_ckpt).eval().cuda()

    for split in data_cfg.keys():
        print(f'Extracting latents for the {split} split')
        this_latent_dir = latent_dir / split
        this_latent_dir.mkdir(parents=True, exist_ok=True)
        rank_txt_path = this_latent_dir / f'processed_videos_rank{local_rank}.txt'
        rank_fail_txt_path = this_latent_dir / f'failed_videos_rank{local_rank}.txt'

        # setup datasets
        dataset, loader = setup_dataset(split)
        log.info(f'Number of samples: {len(dataset)}')
        log.info(f'Number of batches: {len(loader)}')

        with open(rank_txt_path, 'a') as rank_txt, open(rank_fail_txt_path, 'a') as fail_txt:
            for curr_iter, data in enumerate(tqdm(loader)):
                if data is None:
                    continue
                bs = len(data['id'])
                for bi in range(bs):
                    rel_src = Path(data['video_rel_path'][bi])
                    target_path = (this_latent_dir / rel_src).with_suffix('.pth')
                    if target_path.is_file():
                        continue
                    target_path.parent.mkdir(parents=True, exist_ok=True)

                    try:
                        sync_video = data['sync_video'][bi:bi + 1].cuda(non_blocking=True)
                        if sync_video.shape[1] < 16:
                            raise RuntimeError(f'sync video too short for segmenting: {sync_video.shape[1]} < 16')
                        sync_features = feature_extractor.encode_video_with_sync(sync_video).detach().cpu()[0]

                        sample_out = {
                            'id': data['id'][bi],
                            'video_rel_path': data['video_rel_path'][bi],
                            'sync_features': sync_features,
                        }

                        if USE_CLIP_VIDEO:
                            clip_video = data['clip_video'][bi:bi + 1].cuda(non_blocking=True)
                            clip_features = feature_extractor.encode_video_with_clip(clip_video).detach().cpu()[0]
                            sample_out['clip_features'] = clip_features

                        torch.save(sample_out, target_path)
                        rank_txt.write(f'{data["video_rel_path"][bi]}\n')
                    except Exception as e:
                        err_msg = f'{data["video_rel_path"][bi]}\t{type(e).__name__}: {e}'
                        fail_txt.write(err_msg + '\n')
                        log.error(f'Skip sample due to feature extraction error: {err_msg}')

        distributed.barrier()
        if local_rank == 0:
            merged_txt_path = this_latent_dir / 'processed_videos.txt'
            merged_paths = []
            for rank in range(world_size):
                part = this_latent_dir / f'processed_videos_rank{rank}.txt'
                if not part.is_file():
                    continue
                with open(part, 'r') as f:
                    merged_paths.extend([line.strip() for line in f if line.strip()])
            merged_paths = sorted(set(merged_paths))
            with open(merged_txt_path, 'w') as f:
                for p in merged_paths:
                    f.write(p + '\n')
            merged_fail_txt_path = this_latent_dir / 'failed_videos.txt'
            merged_fails = []
            for rank in range(world_size):
                part = this_latent_dir / f'failed_videos_rank{rank}.txt'
                if not part.is_file():
                    continue
                with open(part, 'r') as f:
                    merged_fails.extend([line.rstrip('\n') for line in f if line.strip()])
            merged_fails = sorted(set(merged_fails))
            with open(merged_fail_txt_path, 'w') as f:
                for line in merged_fails:
                    f.write(line + '\n')
            print(f'Extraction done for {split}. Per-sample files saved under: {this_latent_dir}')


if __name__ == '__main__':
    extract()
    distributed.destroy_process_group()
