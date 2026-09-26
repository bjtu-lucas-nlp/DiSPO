#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEEDS=(1958 2027 3407 4561 5779)
METHODS=(sdpo chosen_nll ref_floor static_support dehall_sdpo)
EVAL_SPLIT="${EVAL_SPLIT:-validation}"
if [[ "${EVAL_SPLIT}" == "test" && "${FROZEN_CONFIG:-0}" != "1" ]]; then
  echo "ERROR: set FROZEN_CONFIG=1 only after validation freezes K/lambda/checkpoint" >&2
  exit 2
fi
if [[ "${EVAL_SPLIT}" == "test" && "${SKIP_TRAIN:-0}" != "1" ]]; then
  echo "ERROR: test evaluation must use existing frozen checkpoints; set SKIP_TRAIN=1" >&2
  exit 2
fi
for seed in "${SEEDS[@]}"; do
  bash "${PROJECT_DIR}/commands/05_evaluate_ranking.sh" sft "${seed}" 0 "${EVAL_SPLIT}"
  bash "${PROJECT_DIR}/commands/03_generate_evaluate.sh" sft "${seed}" 0 greedy "${EVAL_SPLIT}"
  bash "${PROJECT_DIR}/commands/03_generate_evaluate.sh" sft "${seed}" 0 sample10 "${EVAL_SPLIT}"
  for method in "${METHODS[@]}"; do
    if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
      bash "${PROJECT_DIR}/commands/02_train.sh" "${method}" "${seed}" 3
    fi
    bash "${PROJECT_DIR}/commands/05_evaluate_ranking.sh" "${method}" "${seed}" 3 "${EVAL_SPLIT}"
    bash "${PROJECT_DIR}/commands/03_generate_evaluate.sh" "${method}" "${seed}" 3 greedy "${EVAL_SPLIT}"
    bash "${PROJECT_DIR}/commands/03_generate_evaluate.sh" "${method}" "${seed}" 3 sample10 "${EVAL_SPLIT}"
    if [[ "${RUN_BEAM10:-0}" == "1" ]]; then
      bash "${PROJECT_DIR}/commands/03_generate_evaluate.sh" "${method}" "${seed}" 3 beam10 "${EVAL_SPLIT}"
    fi
    if [[ "${RUN_CONSTRAINED10:-0}" == "1" ]]; then
      bash "${PROJECT_DIR}/commands/03_generate_evaluate.sh" "${method}" "${seed}" 3 constrained10 "${EVAL_SPLIT}"
    fi
  done
done
