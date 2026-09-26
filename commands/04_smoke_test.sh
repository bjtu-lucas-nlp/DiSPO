#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEED="${1:-1958}"
export SFT_ADAPTER="${SFT_ADAPTER:-${RUN_ROOT}/sft/seed${SEED}/final_model}"
export RUN_ROOT="${RUN_ROOT}/smoke"
export TRAIN_EXTRA_ARGS="--max_steps 2 --max_train_samples 32 --max_validation_samples 16"
export MAX_EVAL_SAMPLES=8
bash "${PROJECT_DIR}/commands/02_train.sh" dehall_sdpo "${SEED}" 3
bash "${PROJECT_DIR}/commands/03_generate_evaluate.sh" dehall_sdpo "${SEED}" 3 greedy validation
