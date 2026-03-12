#!/usr/bin/env bash
set -euo pipefail

module load cuda/12.6

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Usage:
#   TRAIN_DATA_PATH=/path/to/train.json EVAL_DATA_PATH=/path/to/eval.json bash train_dub_att.sh
# or:
#   bash train_dub_att.sh /path/to/train.json /path/to/eval.json

TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-${1:-/scratch/u5ge/yuncy.u5ge/LipRD/dataset/lrs3_vox_train_with_video_feature_audio.json}}"
EVAL_DATA_PATH="${EVAL_DATA_PATH:-${2:-/scratch/u5ge/yuncy.u5ge/LipRD/dataset/lrs3_vox_test_with_video_feature_audio.json}}"

if [[ -z "${TRAIN_DATA_PATH}" || -z "${EVAL_DATA_PATH}" ]]; then
  echo "[ERROR] Missing dataset path."
  echo "Usage: bash train_dub_att.sh <train_data_path> <eval_data_path>"
  echo "Or set env: TRAIN_DATA_PATH=... EVAL_DATA_PATH=... bash train_dub_att.sh"
  exit 1
fi

LLM_MODEL_NAME_OR_PATH="${LLM_MODEL_NAME_OR_PATH:-HKUSTAudio/Llasa-1B}"
OUTPUT_DIR="${OUTPUT_DIR:-/scratch/u5ge/yuncy.u5ge/Lladub/train_results_att/$(date +%Y%m%d_%H%M%S)}"
CACHE_DIR="${CACHE_DIR:-}"

NUM_GPUS="${NUM_GPUS:-1}"
MASTER_PORT="${MASTER_PORT:-29513}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-$SCRIPT_DIR/ds_config_zero2.json}"

NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-80}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-4}"
PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-8}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
LEARNING_RATE="${LEARNING_RATE:-2e-6}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
EVAL_STEPS="${EVAL_STEPS:-1000}"
SAVE_STEPS="${SAVE_STEPS:-5000}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
DATALOADER_PREFETCH_FACTOR="${DATALOADER_PREFETCH_FACTOR:-4}"
MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-2048}"

RUN_NAME="${RUN_NAME:-dub-online-att-lr${LEARNING_RATE}-bs${PER_DEVICE_TRAIN_BATCH_SIZE}x${GRADIENT_ACCUMULATION_STEPS}-$(date +%m%d-%H%M)}"
REPORT_TO="${REPORT_TO:-wandb}"
WANDB_PROJECT="${WANDB_PROJECT:-lladub-online-finetune}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"

mkdir -p "$OUTPUT_DIR"
export WANDB_PROJECT

cmd=(
  torchrun
  --nproc_per_node "$NUM_GPUS"
  --master_port "$MASTER_PORT"
  finetune_online_att.py
  --llm_model_name_or_path "$LLM_MODEL_NAME_OR_PATH"
  --train_data_path "$TRAIN_DATA_PATH"
  --eval_data_path "$EVAL_DATA_PATH"
  --output_dir "$OUTPUT_DIR"
  --num_train_epochs "$NUM_TRAIN_EPOCHS"
  --per_device_train_batch_size "$PER_DEVICE_TRAIN_BATCH_SIZE"
  --per_device_eval_batch_size "$PER_DEVICE_EVAL_BATCH_SIZE"
  --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS"
  --learning_rate "$LEARNING_RATE"
  --logging_steps "$LOGGING_STEPS"
  --eval_strategy steps
  --eval_steps "$EVAL_STEPS"
  --save_strategy steps
  --save_steps "$SAVE_STEPS"
  --save_total_limit 10
  --lr_scheduler_type cosine
  --warmup_ratio 0.03
  --weight_decay 0.01
  --adam_beta2 0.95
  --bf16 True
  --gradient_checkpointing False
  --dataloader_num_workers "$DATALOADER_NUM_WORKERS"
  --dataloader_prefetch_factor "$DATALOADER_PREFETCH_FACTOR"
  --model_max_length "$MODEL_MAX_LENGTH"
  --deepspeed "$DEEPSPEED_CONFIG"
  --report_to "$REPORT_TO"
  --run_name "$RUN_NAME"
)

if [[ -n "$CACHE_DIR" ]]; then
  cmd+=(--cache_dir "$CACHE_DIR")
fi

if [[ -n "$RESUME_FROM_CHECKPOINT" ]]; then
  cmd+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
fi

echo "[INFO] Launching online att finetune"
printf ' %q' "${cmd[@]}"
echo

"${cmd[@]}"
