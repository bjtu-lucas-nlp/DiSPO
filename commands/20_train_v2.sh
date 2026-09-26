#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"

ARM="${1:?usage: commands/20_train_v2.sh ARM SEED}"
SEED="${2:?usage: commands/20_train_v2.sh ARM SEED}"
SFT_ADAPTER="${SFT_ADAPTER:-${RUN_ROOT}/sft/seed${SEED}/final_model}"
OUTPUT_DIR="${RUN_ROOT}/v2/${ARM}/seed${SEED}"
RUN_NAME="${EXPERIMENT_DATASET}_mistral_${ARM}_seed${SEED}"
V2_PREFERENCE_NEG_NUM=3
V2_RANK_LOSS=none
V2_LAMBDA_RANK=0
V2_SLATE_MASS_MODE=none
V2_LAMBDA_SLATE_MASS=0
V2_SLATE_MASS_BUDGET=0
V2_SLATE_MASS_BUDGET_RULE=not_applicable
V2_MASS_CALIBRATION_JSON=""
V2_LAMBDA_SEQUENCE_NLL=0
V2_LAMBDA_SUPPORT=0
V2_SUPPORT_SOURCE=none

add_legacy_dehall() {
  if [[ -z "${SUPPORT_CATALOG_PATH:-}" ]]; then
    if [[ "${ALLOW_OBSERVED_UNION_DIAGNOSTIC:-0}" != "1" ]]; then
      echo "DeHall arms require an authoritative ex-ante SUPPORT_CATALOG_PATH." >&2
      echo "Set ALLOW_OBSERVED_UNION_DIAGNOSTIC=1 only for a labelled legacy diagnostic." >&2
      exit 2
    fi
  elif [[ "${SUPPORT_CATALOG_SCOPE:-}" != "authoritative_ex_ante" ]]; then
    echo "External DeHall catalogs must set SUPPORT_CATALOG_SCOPE=authoritative_ex_ante" >&2
    exit 2
  fi
  V2_LAMBDA_SUPPORT="${LAMBDA_SUPPORT:-0.03}"
  V2_SUPPORT_SOURCE=on_policy
}

add_lpr_full_slate() {
  V2_RANK_LOSS=policy_listnet
  V2_LAMBDA_RANK="${LAMBDA_RANK:-0.1}"
}

add_dual_mass_full_slate() {
  : "${MASS_BUDGET:?Set MASS_BUDGET in nats from scripts/calibrate_slate_mass.py}"
  : "${MASS_CALIBRATION_JSON:?Set MASS_CALIBRATION_JSON to the bound SFT validation calibration}"
  V2_SLATE_MASS_MODE=dual
  V2_LAMBDA_SLATE_MASS="${DUAL_INIT:-0.0}"
  V2_SLATE_MASS_BUDGET="${MASS_BUDGET}"
  V2_SLATE_MASS_BUDGET_RULE="${MASS_BUDGET_RULE:-fixed_nats}"
  V2_MASS_CALIBRATION_JSON="${MASS_CALIBRATION_JSON}"
}

case "${ARM}" in
  sdpo_v2_compute_matched)
    ;;
  sdpo_v2_lpr20|sdpo_v2_lpr_full_slate)
    add_lpr_full_slate
    ;;
  sdpo_v2_dual_mass20|sdpo_v2_dual_mass_full_slate)
    add_dual_mass_full_slate
    ;;
  sdpo_v2_lpr20_dual_mass20|sdpo_v2_lpr_full_slate_dual_mass_full_slate)
    add_lpr_full_slate
    add_dual_mass_full_slate
    ;;
  sdpo_v2_k19_compute_matched)
    case "${EXPERIMENT_DATASET}" in
      amazon_movie|amazon_cd)
        echo "K=19 preference is undefined for ${EXPERIMENT_DATASET}: frozen negative_pool has K=3" >&2
        exit 2
        ;;
    esac
    V2_PREFERENCE_NEG_NUM=19
    ;;
  dehall_v2_compute_matched)
    add_legacy_dehall
    ;;
  dehall_v2_lpr20|dehall_v2_lpr_full_slate)
    add_legacy_dehall
    add_lpr_full_slate
    ;;
  dehall_v2_dual_mass20|dehall_v2_dual_mass_full_slate)
    add_legacy_dehall
    add_dual_mass_full_slate
    ;;
  dehall_v2_lpr20_dual_mass20|dehall_v2_lpr_full_slate_dual_mass_full_slate)
    add_legacy_dehall
    add_lpr_full_slate
    add_dual_mass_full_slate
    ;;
  sdpo_v2_sequence_nll)
    V2_LAMBDA_SEQUENCE_NLL="${LAMBDA_SEQUENCE_NLL:-0.1}"
    ;;
  *)
    echo "Unknown ARM=${ARM}" >&2
    echo "Use *_full_slate arm names; legacy *20 aliases remain accepted" >&2
    exit 2
    ;;
esac

cd "${PROJECT_DIR}"
TRAIN_CMD=("${PYTHON_BIN}" -u -m scripts.train_v2
  --model_name "${MODEL_NAME}"
  --sft_adapter "${SFT_ADAPTER}"
  --artifact_dir "${ARTIFACT_DIR}"
  --output_dir "${OUTPUT_DIR}"
  --run_name "${RUN_NAME}"
  --wandb_project "${WANDB_PROJECT:-}"
  --seed "${SEED}"
  --preference_neg_num "${V2_PREFERENCE_NEG_NUM}"
  --rank_neg_num 19
  --slate_size 20
  --min_slate_size "${MIN_SLATE_SIZE:-19}"
  --beta "${BETA:-0.1}"
  --rank_loss "${V2_RANK_LOSS}"
  --lambda_rank "${V2_LAMBDA_RANK}"
  --rank_temperature "${RANK_TEMPERATURE:-1.0}"
  --slate_mass_mode "${V2_SLATE_MASS_MODE}"
  --lambda_slate_mass "${V2_LAMBDA_SLATE_MASS}"
  --slate_mass_budget "${V2_SLATE_MASS_BUDGET}"
  --slate_mass_budget_rule "${V2_SLATE_MASS_BUDGET_RULE}"
  --slate_mass_calibration_json "${V2_MASS_CALIBRATION_JSON}"
  --slate_mass_dual_lr "${DUAL_LR:-0.01}"
  --slate_mass_dual_max "${DUAL_MAX:-100.0}"
  --lambda_sequence_nll "${V2_LAMBDA_SEQUENCE_NLL}"
  --lambda_support "${V2_LAMBDA_SUPPORT}"
  --support_source "${V2_SUPPORT_SOURCE}"
  --support_catalog_path "${SUPPORT_CATALOG_PATH:-}"
  --support_catalog_scope "${SUPPORT_CATALOG_SCOPE:-}"
  --support_prefix_mode all_alive
  --support_reduction trajectory_sum
  --support_warmup_steps "${SUPPORT_WARMUP_STEPS:-0}"
  --sample_max_new_tokens "${SAMPLE_MAX_NEW_TOKENS:-64}"
  --sample_temperature "${SAMPLE_TEMPERATURE:-1.0}"
  --sample_top_p "${SAMPLE_TOP_P:-0.9}"
  --batch_size "${BATCH_SIZE:-1}"
  --eval_batch_size "${EVAL_BATCH_SIZE:-1}"
  --gradient_accumulation_steps "${GRAD_ACCUM:-16}"
  --learning_rate "${LEARNING_RATE:-1e-5}"
  --eval_step "${EVAL_STEP:-0.1}"
  --logging_steps "${LOGGING_STEPS:-1}"
  --no-logging_nan_inf_filter
  --save_total_limit "${SAVE_TOTAL_LIMIT:-20}"
  --num_train_epochs "${DPO_EPOCHS:-3}"
  --cutoff_len "${CUTOFF_LEN:-2048}"
  --max_prompt_length "${MAX_PROMPT_LENGTH:-1536}"
  --max_response_length "${MAX_RESPONSE_LENGTH:-256}"
  --preference_micro_batch_size "${PREFERENCE_MICRO_BATCH_SIZE:-20}")

if [[ -n "${SAMPLE_TOP_K:-}" ]]; then
  TRAIN_CMD+=(--sample_top_k "${SAMPLE_TOP_K}")
fi
if [[ -n "${TRAINER_RESUME:-}" ]]; then
  TRAIN_CMD+=(--trainer_resume "${TRAINER_RESUME}")
fi
CUDA_VISIBLE_DEVICES="${GPU}" "${TRAIN_CMD[@]}"
