#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEED="${1:?usage: commands/01_sft.sh SEED}"
OUTPUT_DIR="${RUN_ROOT}/sft/seed${SEED}"
mkdir -p "${OUTPUT_DIR}"
cd "${PROJECT_DIR}"

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u scripts/sft.py \
  --model_name "${MODEL_NAME}" \
  --artifact_dir "${ARTIFACT_DIR}" \
  --run_name "${EXPERIMENT_DATASET}_mistral_sft_seed${SEED}" \
  --wandb_project "${WANDB_PROJECT:-}" \
  --batch_size "${BATCH_SIZE:-4}" \
  --gradient_accumulation_steps "${GRAD_ACCUM:-4}" \
  --learning_rate "${LEARNING_RATE:-1e-5}" \
  --eval_step "${EVAL_STEP:-0.1}" \
  --logging_steps "${LOGGING_STEPS:-1}" \
  --no-logging_nan_inf_filter \
  --save_total_limit "${SAVE_TOTAL_LIMIT:-20}" \
  --num_train_epochs "${SFT_EPOCHS:-3}" \
  --cutoff_len 2048 \
  --max_prompt_length 1536 \
  --max_response_length 256 \
  --seed "${SEED}" \
  --output_dir "${OUTPUT_DIR}"
