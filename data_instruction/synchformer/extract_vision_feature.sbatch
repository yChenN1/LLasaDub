#!/bin/bash
#SBATCH --job-name=extract_feature

#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=1-00:00:00
#SBATCH --output=./slurm_run/%x.%j.out
#SBATCH --error=./slurm_run/%x.%j.err

set -eo pipefail


# 2) 进入项目目录
cd /home/u5ge/yuncy.u5ge/code/LLaSA_training/data_instruction/synchformer

# 3) 运行（4卡）
torchrun \
  --standalone \
  --nnodes=1 \
  --nproc_per_node=4 \
  extract_video_training_latent.py \
  --latent_dir /scratch/u5ge/yuncy.u5ge/Lladub/datasets/synchformer_video_latents
