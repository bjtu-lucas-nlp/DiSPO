#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"

cd "${PROJECT_DIR}"
"${PYTHON_BIN}" scripts/materialize_data.py \
  --dataset "${EXPERIMENT_DATASET}" \
  --new_data_root "${NEW_DATA_ROOT}" \
  --prompt_path "${PROMPT_PATH}" \
  --output_dir "${ARTIFACT_DIR}" \
  --max_negatives "${MAX_NEGATIVES:-19}" \
  --seed 1958
