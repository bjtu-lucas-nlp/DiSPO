#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"

METHOD="${1:?usage: commands/03_generate_evaluate.sh METHOD SEED K PROTOCOL [SPLIT]}"
SEED="${2:?usage: commands/03_generate_evaluate.sh METHOD SEED K PROTOCOL [SPLIT]}"
K="${3:?usage: commands/03_generate_evaluate.sh METHOD SEED K PROTOCOL [SPLIT]}"
PROTOCOL="${4:?protocol must be greedy, beam10, sample10, or constrained10}"
SPLIT="${5:-validation}"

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

case "${PROTOCOL}" in
  greedy)
    DECODE_MODE=free
    NUM_BEAMS_VALUE=1
    NUM_RETURNS_VALUE=1
    EXPECTED_PROTOCOL=free_greedy
    ;;
  beam10)
    DECODE_MODE=free
    NUM_BEAMS_VALUE=10
    NUM_RETURNS_VALUE=10
    EXPECTED_PROTOCOL=free_beam10
    ;;
  sample10)
    DECODE_MODE=sample
    NUM_BEAMS_VALUE=1
    NUM_RETURNS_VALUE=10
    EXPECTED_PROTOCOL=nucleus_sample10
    ;;
  constrained10)
    DECODE_MODE=constrained
    NUM_BEAMS_VALUE=10
    NUM_RETURNS_VALUE=10
    EXPECTED_PROTOCOL=constrained_beam10
    ;;
  *)
    echo "ERROR: protocol must be greedy, beam10, sample10, or constrained10" >&2
    exit 2
    ;;
esac

RESULT_DIR="${RUN_ROOT}/results/${METHOD}/seed${SEED}_k${K}/${SPLIT}_${PROTOCOL}"
PREDICTIONS="${RESULT_DIR}/predictions.jsonl"
mkdir -p "${RESULT_DIR}"
cd "${PROJECT_DIR}"
GENERATE_CMD=(
  "${PYTHON_BIN}" -u -m scripts.generate
  --model_name "${MODEL_NAME}"
  --adapter_path "${RESOLVED_ADAPTER}"
  --policy_run_config "${POLICY_RUN_CONFIG:-}"
  --artifact_dir "${ARTIFACT_DIR}"
  --split "${SPLIT}"
  --output_jsonl "${PREDICTIONS}"
  --decode_mode "${DECODE_MODE}"
  --num_beams "${NUM_BEAMS_VALUE}"
  --num_return_sequences "${NUM_RETURNS_VALUE}"
  --temperature "${TEMPERATURE:-1.0}"
  --top_p "${TOP_P:-0.9}"
  --max_new_tokens "${MAX_NEW_TOKENS:-256}"
  --max_prompt_length "${MAX_PROMPT_LENGTH:-1536}"
  --seed "${SEED}"
  --max_samples "${MAX_EVAL_SAMPLES:-0}"
)
if (( ${MAX_EVAL_SAMPLES:-0} > 0 )); then
  GENERATE_CMD+=(--allow_smoke_subset)
fi
CUDA_VISIBLE_DEVICES="${GPU}" "${GENERATE_CMD[@]}"

EVAL_CMD=(
  "${PYTHON_BIN}" -u -m scripts.evaluate
  --predictions "${PREDICTIONS}"
  --catalog "${EVALUATION_CATALOG:-${ARTIFACT_DIR}/catalog.json}"
  --artifact_dir "${ARTIFACT_DIR}"
  --output_dir "${RESULT_DIR}"
  --top_k "${NUM_RETURNS_VALUE}"
  --expected_protocol "${EXPECTED_PROTOCOL}"
  --bootstrap_samples "${BOOTSTRAP_SAMPLES:-10000}"
  --seed "${SEED}"
)
if [[ -n "${ADJUDICATIONS:-}" ]]; then
  EVAL_CMD+=(--adjudications "${ADJUDICATIONS}")
fi
if [[ -n "${EVALUATION_CATALOG:-}" ]]; then
  : "${EVALUATION_CATALOG_SCOPE:?set EVALUATION_CATALOG_SCOPE for an external catalog}"
  EVAL_CMD+=(--allow_catalog_mismatch --catalog_scope "${EVALUATION_CATALOG_SCOPE}")
fi
"${EVAL_CMD[@]}"
