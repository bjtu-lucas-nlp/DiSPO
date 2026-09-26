#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"

METHOD="${1:?usage: commands/02_train.sh METHOD SEED K}"
SEED="${2:?usage: commands/02_train.sh METHOD SEED K}"
K="${3:?usage: commands/02_train.sh METHOD SEED K}"
SFT_ADAPTER="${SFT_ADAPTER:-${RUN_ROOT}/sft/seed${SEED}/final_model}"
OUTPUT_DIR="${RUN_ROOT}/${METHOD}/seed${SEED}_k${K}"
RUN_NAME="${EXPERIMENT_DATASET}_mistral_${METHOD}_seed${SEED}_k${K}"
EXTRA_ARGS=()

case "${METHOD}" in
  sdpo)
    ;;
  chosen_nll)
    EXTRA_ARGS+=(--lambda_nll "${LAMBDA_NLL:-0.1}")
    ;;
  ref_floor)
    EXTRA_ARGS+=(--lambda_floor "${LAMBDA_FLOOR:-0.1}" --floor_margin "${FLOOR_MARGIN:-0.0}")
    ;;
  static_support)
    EXTRA_ARGS+=(
      --lambda_support "${LAMBDA_SUPPORT:-0.03}"
      --support_source chosen_static
      --support_prefix_mode all_alive
    )
    ;;
  dehall_sdpo)
    EXTRA_ARGS+=(
      --lambda_support "${LAMBDA_SUPPORT:-0.03}"
      --support_source on_policy
      --support_prefix_mode all_alive
      --support_reduction trajectory_sum
      --support_warmup_steps "${SUPPORT_WARMUP_STEPS:-100}"
      --sample_max_new_tokens "${SAMPLE_MAX_NEW_TOKENS:-64}"
      --sample_temperature "${SAMPLE_TEMPERATURE:-1.0}"
      --sample_top_p "${SAMPLE_TOP_P:-0.9}"
    )
    ;;
  dehall_first_exit)
    EXTRA_ARGS+=(
      --lambda_support "${LAMBDA_SUPPORT:-0.03}"
      --support_source on_policy
      --support_prefix_mode first_exit
      --support_ooc_only
      --support_reduction trajectory_sum
      --support_warmup_steps "${SUPPORT_WARMUP_STEPS:-100}"
    )
    ;;
  *)
    echo "Unknown METHOD=${METHOD}; use sdpo|chosen_nll|ref_floor|static_support|dehall_sdpo|dehall_first_exit" >&2
    exit 2
    ;;
esac

mkdir -p "${OUTPUT_DIR}"
cd "${PROJECT_DIR}"
TRAIN_CMD=("${PYTHON_BIN}" -u scripts/train.py \
  --model_name "${MODEL_NAME}" \
  --sft_adapter "${SFT_ADAPTER}" \
  --artifact_dir "${ARTIFACT_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --run_name "${RUN_NAME}" \
  --wandb_project "${WANDB_PROJECT:-}" \
  --seed "${SEED}" \
  --neg_num "${K}" \
  --batch_size "${BATCH_SIZE:-4}" \
  --eval_batch_size "${EVAL_BATCH_SIZE:-4}" \
  --gradient_accumulation_steps "${GRAD_ACCUM:-4}" \
  --learning_rate "${LEARNING_RATE:-1e-5}" \
  --eval_step "${EVAL_STEP:-0.1}" \
  --logging_steps "${LOGGING_STEPS:-1}" \
  --no-logging_nan_inf_filter \
  --save_total_limit "${SAVE_TOTAL_LIMIT:-20}" \
  --beta "${BETA:-0.1}" \
  --num_train_epochs "${DPO_EPOCHS:-3}" \
  --cutoff_len 2048 \
  --max_prompt_length 1536 \
  --max_response_length 256 \
  --preference_micro_batch_size "${PREFERENCE_MICRO_BATCH_SIZE:-4}")
if [[ "${METHOD}" != "sdpo" ]]; then
  TRAIN_CMD+=("${EXTRA_ARGS[@]}")
fi
if [[ -n "${TRAIN_EXTRA_ARGS:-}" ]]; then
  read -r -a PARSED_TRAIN_EXTRA <<< "${TRAIN_EXTRA_ARGS}"
  TRAIN_CMD+=("${PARSED_TRAIN_EXTRA[@]}")
fi
CUDA_VISIBLE_DEVICES="${GPU}" "${TRAIN_CMD[@]}"
