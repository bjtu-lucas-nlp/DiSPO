#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"

METHOD="${1:?usage: commands/05_evaluate_ranking.sh METHOD SEED K [SPLIT]}"
SEED="${2:?usage: commands/05_evaluate_ranking.sh METHOD SEED K [SPLIT]}"
K="${3:?usage: commands/05_evaluate_ranking.sh METHOD SEED K [SPLIT]}"
SPLIT="${4:-validation}"

if [[ -n "${ADAPTER_PATH:-}" ]]; then
  RESOLVED_ADAPTER="${ADAPTER_PATH}"
elif [[ "${METHOD}" == "sft" ]]; then
  RESOLVED_ADAPTER="${RUN_ROOT}/sft/seed${SEED}/final_model"
else
  RESOLVED_ADAPTER="${RUN_ROOT}/${METHOD}/seed${SEED}_k${K}/final_adapter"
fi
if [[ ! -f "${RESOLVED_ADAPTER}/adapter_config.json" ]]; then
  echo "ERROR: missing adapter_config.json: ${RESOLVED_ADAPTER}" >&2
  exit 2
fi
if [[ ! -f "${RESOLVED_ADAPTER}/policy_manifest.json" ]]; then
  echo "ERROR: missing policy_manifest.json; run scripts.bind_policy_manifest first: ${RESOLVED_ADAPTER}" >&2
  exit 2
fi

RESULT_DIR="${RUN_ROOT}/results/${METHOD}/seed${SEED}_k${K}/${SPLIT}_candidate_ranking"
mkdir -p "${RESULT_DIR}"
cd "${PROJECT_DIR}"

RANKING_CMD=(
  "${PYTHON_BIN}" -u -m scripts.evaluate_ranking
  --model_name "${MODEL_NAME}"
  --adapter_path "${RESOLVED_ADAPTER}"
  --policy_run_config "${POLICY_RUN_CONFIG:-}"
  --artifact_dir "${ARTIFACT_DIR}"
  --split "${SPLIT}"
  --output_dir "${RESULT_DIR}"
  --ks 1 3 5 10
  --beta "${BETA:-0.1}"
  --cutoff_len "${CUTOFF_LEN:-2048}"
  --max_prompt_length "${MAX_PROMPT_LENGTH:-1536}"
  --max_response_length "${MAX_RESPONSE_LENGTH:-256}"
  --score_batch_size "${SCORE_BATCH_SIZE:-4}"
  --score_batching "${SCORE_BATCHING:-flat}"
  --bootstrap_samples "${BOOTSTRAP_SAMPLES:-10000}"
  --seed "${SEED}"
  --max_samples "${MAX_EVAL_SAMPLES:-0}"
)
if (( ${MAX_EVAL_SAMPLES:-0} > 0 )); then
  RANKING_CMD+=(--allow_smoke_subset)
fi
if [[ -n "${REFERENCE_ADAPTER:-}" ]]; then
  RANKING_CMD+=(--reference_adapter_path "${REFERENCE_ADAPTER}")
fi
CUDA_VISIBLE_DEVICES="${GPU}" "${RANKING_CMD[@]}"
