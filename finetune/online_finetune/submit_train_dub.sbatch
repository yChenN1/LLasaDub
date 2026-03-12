#!/bin/bash
#SBATCH --job-name=run_llasa

#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=1-00:00:00
#SBATCH --output=./slurm_run/%x.%j.out
#SBATCH --error=./slurm_run/%x.%j.err


set -euo pipefail

# Optional: keep if your cluster requires module env
module load cuda/12.6 || true
  

# Make torchrun use exactly the GPUs granted by Slurm
if [[ -n "${SLURM_GPUS_ON_NODE:-}" ]]; then
  export NUM_GPUS="${SLURM_GPUS_ON_NODE}"
else
  export NUM_GPUS=1
fi

# You can override these when submitting, e.g.
# sbatch --export=ALL,TRAIN_DATA_PATH=/path/a.json,EVAL_DATA_PATH=/path/b.json submit_train_dub.sbatch
export TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-/scratch/u5ge/yuncy.u5ge/LipRD/dataset/lrs3_vox_train_with_video_feature_audio.json}"
export EVAL_DATA_PATH="${EVAL_DATA_PATH:-/scratch/u5ge/yuncy.u5ge/LipRD/dataset/lrs3_vox_test_with_video_feature_audio.json}"
export MASTER_PORT="${MASTER_PORT:-$((10000 + SLURM_JOB_ID % 50000))}"


bash train_dub.sh
