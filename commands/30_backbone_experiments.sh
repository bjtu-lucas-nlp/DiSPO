#!/usr/bin/env bash
# Standalone raw-completion protocol: do not source this script.
# DRY_RUN=1 prints commands only; no model loading, file checks, or file writes.
# MODEL_NAME may select a different local directory for the SAME backbone.
# BATCH_SIZE * GRAD_ACCUM must remain 16 on one GPU. The default is 2 * 8;
# use BATCH_SIZE=1 GRAD_ACCUM=16 EVAL_BATCH_SIZE=1 for a lower-memory fallback.
# infer_* defaults to validation; EVAL_SPLIT=test is an explicit later choice.
set -euo pipefail

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }
if [[ $# -lt 3 || $# -gt 4 ]]; then
  fail "Usage: bash commands/30_backbone_experiments.sh qwen3_8b|llama31_8b_instruct DATASET STAGE [SEED]"
fi
BACKBONE="$1"
DATASET="$2"
STAGE="$3"
SEED="${4:-1958}"
case "$BACKBONE" in
  qwen3_8b) MODEL_FOLDER=Qwen3-8B; MODEL_TYPE=qwen3 ;;
  llama31_8b_instruct) MODEL_FOLDER=Llama-3.1-8B-Instruct; MODEL_TYPE=llama ;;
  *) fail "Unsupported backbone: $BACKBONE" ;;
esac
case "$DATASET" in
  movielens|yelp|amazon_book) EXPECTED_NEGATIVES=19 ;;
  amazon_movie|amazon_cd) EXPECTED_NEGATIVES=3 ;;
  *) fail "Unsupported dataset: $DATASET" ;;
esac
case "$STAGE" in
  preflight|sft|dpo|sdpo|calibrate|dehall|infer_sft|infer_dpo|infer_sdpo|infer_dehall) ;;
  *) fail "Unsupported stage: $STAGE" ;;
esac
[[ "$SEED" =~ ^[0-9]+$ ]] || fail "SEED must be a non-negative integer"
GPU="${GPU:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DRY_RUN="${DRY_RUN:-0}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-2}"
EVAL_SPLIT="${EVAL_SPLIT:-validation}"
[[ "$GPU" =~ ^[0-9]+$ ]] || fail "GPU must identify one CUDA device, not a device list"
[[ "$DRY_RUN" == 0 || "$DRY_RUN" == 1 ]] || fail "DRY_RUN must be 0 or 1"
[[ "$EVAL_SPLIT" == validation || "$EVAL_SPLIT" == test ]] || fail "EVAL_SPLIT must be validation or test"
for value in "$BATCH_SIZE" "$GRAD_ACCUM" "$EVAL_BATCH_SIZE"; do
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || fail "Batch sizes and accumulation must be positive integers"
done
[[ $((BATCH_SIZE * GRAD_ACCUM)) -eq 16 ]] || fail "This protocol fixes effective batch16: set BATCH_SIZE=2 GRAD_ACCUM=8 (or 1 and 16 for less memory). Inherited 2 and 4 is batch8; inherited 4 and 16 is batch64."
[[ "${WORLD_SIZE:-1}" == 1 ]] || fail "This launcher is single-GPU; unset inherited distributed-launch variables"
[[ -z "${LOCAL_RANK:-}" || "${LOCAL_RANK}" == -1 ]] || fail "Do not run this launcher inside torchrun"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "$PROJECT_DIR/../.." && pwd)"
MODEL_NAME="${MODEL_NAME:-$PROJECT_DIR/../../../../llm/$MODEL_FOLDER}"
# These paths deliberately ignore inherited ARTIFACT_DIR, SFT_ADAPTER, RUN_ROOT,
# calibration, support-catalog, and Mistral-era experiment environment variables.
ARTIFACT_PATH="$PROJECT_DIR/artifacts/legacy_noise1_${DATASET}_prompt1958_neg1958"
PROTOCOL_ROOT="DeHall_LegacyNoise1/BackbonesRawCompletionSFT3EpV1/${BACKBONE}_${DATASET}/seed${SEED}"
TRAIN_ROOT="$REPO_DIR/save_model/$PROTOCOL_ROOT"
EVAL_ROOT="$REPO_DIR/evaluation_result/$PROTOCOL_ROOT"
SFT_OUTPUT="$TRAIN_ROOT/sft"
SFT_PATH="$SFT_OUTPUT/final_model"
DPO_OUTPUT="$TRAIN_ROOT/dpo_k1"
SDPO_OUTPUT="$TRAIN_ROOT/sdpo_k3"
DEHALL_OUTPUT="$TRAIN_ROOT/dehall_full_lpr003"
CAL_OUTPUT="$EVAL_ROOT/sft_calibration"
RANK_OUTPUT="$CAL_OUTPUT/validation_candidate_ranking"
CALIBRATION_PATH="$RANK_OUTPUT/slate_mass_calibration.json"
LOG_PATH="$PROJECT_DIR/logs_backbones/$BACKBONE/$DATASET/seed${SEED}"
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
cd "$PROJECT_DIR"

run() {
  printf 'COMMAND '
  local argument quote="'" replacement="'\\''"
  for argument in "$@"; do
    # POSIX single-quote escaping is also readable by shlex in CPU-only tests.
    printf "'%s' " "${argument//$quote/$replacement}"
  done
  printf '\n'
  if [[ "$DRY_RUN" != 1 ]]; then "$@"; fi
}
fresh_output() {
  if [[ "$DRY_RUN" != 1 && ( -e "$1" || -L "$1" ) ]]; then
    fail "Refusing an existing output: $1. Preserve it; inspect failures or choose a genuinely new experiment, never silently overwrite/resume."
  fi
}

# Read-only validation uses the project's existing identity/hash validators.
# mode=calibration prints only the verified numerical budget for the caller.
validate_state() {
  [[ "$DRY_RUN" != 1 ]] || return 0
  "$PYTHON_BIN" - "$1" "$ARTIFACT_PATH" "$MODEL_NAME" "$MODEL_TYPE" \
    "$DATASET" "$EXPECTED_NEGATIVES" "$SEED" "$SFT_PATH" \
    "$CAL_OUTPUT" "$CALIBRATION_PATH" "${2:-}" <<'PY'
import importlib.metadata
import json
import math
from pathlib import Path
import sys
from packaging.version import Version
from dehallucination_sdpo.data import (
    adapter_run_config_provenance, base_model_provenance,
    catalog_scope_from_manifest, read_records, sha256_json,
    validate_training_artifact_manifest,
)

mode, artifact_raw, model_raw, model_type, dataset, negatives, seed, sft_raw, cal_raw, mass_raw, adapter_raw = sys.argv[1:]
artifact, model, sft, cal, mass = map(Path, (artifact_raw, model_raw, sft_raw, cal_raw, mass_raw))
def require(condition, message):
    if not condition:
        raise ValueError(message)
if mode == "common":
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    require(config.get("model_type") == model_type, "MODEL_NAME is not the selected backbone; clear an inherited Mistral MODEL_NAME")
    version = Version(importlib.metadata.version("transformers"))
    require(Version("4.51") <= version, "This backbone protocol requires transformers>=4.51 for Qwen3 support")
    if version >= Version("4.57"):
        print("WARNING: Transformers is outside requirements.txt's <4.57 tested range. Keep your known-good environment and perform a GPU smoke test; do not blindly downgrade.", file=sys.stderr)
    manifest, _ = validate_training_artifact_manifest(artifact)
    require(manifest.get("dataset") == dataset, "Frozen artifact dataset does not match this command")
    require(manifest.get("protocol") == "legacy_noise_ratio_protocol", "Expected frozen legacy noise-ratio artifacts")
    require(manifest.get("noise_ratio") == 1, "Expected noise_ratio=1 for train/validation")
    require(manifest.get("test_protocol") == "clean", "Expected clean test protocol")
    require(manifest.get("max_negatives") == int(negatives), "Frozen negative-pool size differs from this dataset's protocol")
    require(manifest.get("seed") == 1958, "This artifact namespace requires frozen seed1958 (independent of training seed)")
    require(catalog_scope_from_manifest(manifest) == "observed_union", "This raw-completion protocol preserves the legacy observed-union catalog")
    print(f"Verified {dataset}: frozen noise1/clean-test, Kmax={negatives}, observed_union, raw completion; Transformers {version}")
elif mode == "adapter":
    adapter = Path(adapter_raw)
    require((adapter / "adapter_config.json").is_file(), f"Missing adapter config: {adapter}")
    require(any((adapter / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")), f"Missing adapter weights: {adapter}")
    provenance = adapter_run_config_provenance(str(adapter), "backbone_launcher")
    require(provenance.get("checkpoint_binding_verified") is True, "Adapter requires a completed verified schema-v3 policy manifest")
    require(int(provenance.get("training_seed", -1)) == int(seed), "Adapter training seed differs")
    _, hashes = validate_training_artifact_manifest(artifact)
    require(provenance.get("training_artifact_content_sha256") == sha256_json(hashes), "Adapter used a different frozen artifact")
    base = base_model_provenance(str(model))
    require(base.get("weight_content_hashed") is True, "Complete local base-model weights are required")
    require((provenance.get("base_model_provenance") or {}).get("identity_sha256") == base.get("identity_sha256"), "Adapter belongs to a different base model")
    if adapter.resolve() == sft.resolve():
        require(provenance.get("training_config", {}).get("num_train_epochs") == 3, "This namespace requires the three-epoch SFT initialization")
    print(f"Verified adapter: {adapter}")
elif mode in {"ranking", "calibration"}:
    status = json.loads((cal / "inference_status.json").read_text(encoding="utf-8"))
    require(status.get("completed") is True and status.get("status") == "completed" and status.get("dry_run") is False, "Calibration ranking is incomplete/failed/dry-run; preserve it and inspect its logs")
    require(status.get("tasks") == ["ranking"], "Calibration must contain only SFT validation ranking")
    require(status.get("steps") and all(step.get("status") == "completed" for step in status["steps"]), "Calibration ranking steps are incomplete")
    arguments = status.get("arguments", {})
    for key, expected in {"model_name": model, "adapter_path": sft, "artifact_dir": artifact, "output_dir": cal}.items():
        require(Path(str(arguments.get(key, ""))).resolve() == expected.resolve(), f"Calibration {key} does not match this experiment")
    for key, expected in {"split": "validation", "seed": int(seed), "max_samples": 0, "score_batching": "prompt_slate", "score_batch_size": 20, "cutoff_len": 2048, "max_prompt_length": 1536, "max_response_length": 256, "load_in_4bit": True, "beta": 0.1}.items():
        require(arguments.get(key) == expected, f"Calibration scoring argument mismatch: {key}")
    ranking = cal / "validation_candidate_ranking"
    require((ranking / "candidate_scores.jsonl").is_file() and (ranking / "metrics.json").is_file(), "Calibration ranking outputs are missing")
    if mode == "calibration":
        from dehallucination_sdpo.data_v2 import validate_mass_calibration
        payload = json.loads(mass.read_text(encoding="utf-8"))
        budget = payload.get("mean_mass_nll_nats")
        require(isinstance(budget, (int, float)) and not isinstance(budget, bool) and math.isfinite(budget) and budget >= 0, "Invalid calibration mean mass NLL")
        require(payload.get("dataset") == dataset, "Calibration dataset differs")
        provenance = adapter_run_config_provenance(str(sft), "backbone_calibration")
        _, hashes = validate_training_artifact_manifest(artifact)
        distribution = {}
        for row in read_records(artifact / "validation.jsonl"):
            width = str(len(row["candidates"]))
            distribution[width] = distribution.get(width, 0) + 1
        validate_mass_calibration(str(mass), slate_size=20,
            min_slate_size=min(map(int, distribution)),
            expected_slate_size_distribution=distribution,
            selected_budget_nats=float(budget), budget_selection_rule="preserve_sft_validation_mean",
            sft_adapter_sha256=provenance["sft_initialization_adapter_sha256"],
            training_artifact_content_sha256=sha256_json(hashes), load_in_4bit=True)
        print(format(float(budget), ".17g"))
    else:
        print("Verified completed SFT validation ranking; no inference overwrite")
else:
    raise ValueError(f"Unknown validation mode: {mode}")
PY
}

if [[ "$DRY_RUN" != 1 ]]; then
  mkdir -p "$LOG_PATH"
  STAGE_LOG="$LOG_PATH/${STAGE}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
  (set -o noclobber; : > "$STAGE_LOG")
  printf 'Stage log: %s\n' "$STAGE_LOG"
  exec > >(tee -a "$STAGE_LOG") 2>&1
  validate_state common
else
  printf '# DRY_RUN: no checks, no writes, no GPU. Commands are a plan, not executed results.\n'
fi
printf '# Protocol: raw completion (no native chat template); SFT=3 epoch, preference=3 epochs; batch=%s x %s = 16.\n' "$BATCH_SIZE" "$GRAD_ACCUM"

MODEL_ARGS=(--model_name "$MODEL_NAME" --artifact_dir "$ARTIFACT_PATH")
LENGTH_ARGS=(--cutoff_len 2048 --max_prompt_length 1536 --max_response_length 256)
TRAIN_ARGS=(--seed "$SEED" --wandb_project "" --batch_size "$BATCH_SIZE"
  --gradient_accumulation_steps "$GRAD_ACCUM" --learning_rate 1e-5
  --eval_step 0.1 --logging_steps 1 --no-logging_nan_inf_filter
  --save_total_limit 20 --max_train_samples 0 --max_validation_samples 0
  --load_in_4bit "${LENGTH_ARGS[@]}")
PREF_ARGS=(--sft_adapter "$SFT_PATH" --eval_batch_size "$EVAL_BATCH_SIZE"
  --num_train_epochs 3 --beta 0.1 --lambda_nll 0 --lambda_floor 0 --floor_margin 0
  --warmup_ratio 0.05 --weight_decay 0 --gradient_checkpointing
  --cache_reference_logps --max_steps -1)
INFER_ARGS=("${MODEL_ARGS[@]}" "${LENGTH_ARGS[@]}" --ks 1 3 5 10 --beta 0.1
  --score_batching prompt_slate --score_batch_size 20 --max_new_tokens 256
  --diagnostic_micro_batch_size 1 --temperature 1.0 --top_p 0.9 --top_k 0
  --bootstrap_samples 10000 --seed "$SEED" --max_samples 0 --load_in_4bit)
PYTHON_CMD=(env "CUDA_VISIBLE_DEVICES=$GPU" "$PYTHON_BIN" -u)

case "$STAGE" in
  preflight)
    run "${PYTHON_CMD[@]}" -m scripts.validate_setup "${MODEL_ARGS[@]}" \
      --max_response_length 256 --max_new_tokens 256
    printf '# Preflight checks tokenizer/artifacts/dependencies, not an 8B forward/backward or VRAM fit.\n'
    ;;
  sft)
    fresh_output "$SFT_OUTPUT"
    run "${PYTHON_CMD[@]}" -m scripts.sft "${MODEL_ARGS[@]}" "${TRAIN_ARGS[@]}" \
      --output_dir "$SFT_OUTPUT" --run_name "${BACKBONE}_${DATASET}_raw_sft3_seed${SEED}" \
      --num_train_epochs 3 --lora_r 32 --lora_alpha 8 --lora_dropout 0.1
    ;;
  dpo|sdpo)
    validate_state adapter "$SFT_PATH"
    if [[ "$STAGE" == dpo ]]; then OUTPUT="$DPO_OUTPUT"; K=1; else OUTPUT="$SDPO_OUTPUT"; K=3; fi
    fresh_output "$OUTPUT"
    run "${PYTHON_CMD[@]}" -m scripts.train "${MODEL_ARGS[@]}" "${TRAIN_ARGS[@]}" "${PREF_ARGS[@]}" \
      --output_dir "$OUTPUT" --run_name "${BACKBONE}_${DATASET}_${STAGE}_seed${SEED}" \
      --neg_num "$K" --lambda_support 0 --support_source none \
      --lora_r 32 --lora_alpha 8 --lora_dropout 0.1 --preference_micro_batch_size 4
    ;;
  calibrate)
    validate_state adapter "$SFT_PATH"
    if [[ "$DRY_RUN" == 1 || ! -e "$CAL_OUTPUT" ]]; then
      fresh_output "$CAL_OUTPUT"
      run "${PYTHON_CMD[@]}" inference.py "${INFER_ARGS[@]}" \
        --adapter_path "$SFT_PATH" --output_dir "$CAL_OUTPUT" --split validation --tasks ranking
    fi
    validate_state ranking
    if [[ "$DRY_RUN" == 1 || ( ! -e "$CALIBRATION_PATH" && ! -L "$CALIBRATION_PATH" ) ]]; then
      run "$PYTHON_BIN" -u -m scripts.calibrate_slate_mass \
        --candidate_scores_jsonl "$RANK_OUTPUT/candidate_scores.jsonl" \
        --ranking_metrics_json "$RANK_OUTPUT/metrics.json" \
        --output_json "$CALIBRATION_PATH" --slate_size 20 --min_slate_size 19
    fi
    if [[ "$DRY_RUN" != 1 ]]; then
      VERIFIED_BUDGET="$(validate_state calibration)"
      printf 'Verified bound SFT validation mass budget: %s nats\n' "$VERIFIED_BUDGET"
    fi
    ;;
  dehall)
    validate_state adapter "$SFT_PATH"
    fresh_output "$DEHALL_OUTPUT"
    if [[ "$DRY_RUN" == 1 ]]; then
      VERIFIED_BUDGET=0
      printf '# Dry-run budget 0 is a placeholder ONLY. Real execution reads and verifies this experiment\047s SFT calibration.\n'
    else
      VERIFIED_BUDGET="$(validate_state calibration)"
    fi
    printf 'WARNING: full DeHall uses the legacy OBSERVED-UNION catalog, not an authoritative ex-ante catalog. Keep this diagnostic label.\n'
    run "${PYTHON_CMD[@]}" -m scripts.train_v2 "${MODEL_ARGS[@]}" "${TRAIN_ARGS[@]}" "${PREF_ARGS[@]}" \
      --output_dir "$DEHALL_OUTPUT" --run_name "${BACKBONE}_${DATASET}_dehall_full_lpr003_observed_union_seed${SEED}" \
      --preference_neg_num 3 --rank_neg_num 19 --slate_size 20 --min_slate_size 19 \
      --lambda_sequence_nll 0 --rank_loss policy_listnet --lambda_rank 0.03 --rank_temperature 1.0 \
      --slate_mass_mode dual --lambda_slate_mass 0 --slate_mass_budget "$VERIFIED_BUDGET" \
      --slate_mass_budget_rule preserve_sft_validation_mean --slate_mass_calibration_json "$CALIBRATION_PATH" \
      --slate_mass_dual_lr 0.01 --slate_mass_dual_max 100 \
      --lambda_support 0.03 --support_source on_policy --support_catalog_path "" --support_catalog_scope "" \
      --support_prefix_mode all_alive --support_reduction trajectory_sum --max_support_prefixes 0 \
      --support_warmup_steps 0 --sample_max_new_tokens 64 --sample_temperature 1.0 --sample_top_p 0.9 \
      --sample_top_k 0 --sample_do_sample --max_grad_norm 0.3 --lr_scheduler_type cosine \
      --preference_micro_batch_size 20
    ;;
  infer_*)
    INFERENCE_CMD=("${PYTHON_CMD[@]}" inference.py "${INFER_ARGS[@]}")
    case "$STAGE" in
      infer_sft) POLICY_PATH="$SFT_PATH" ;;
      infer_dpo) POLICY_PATH="$DPO_OUTPUT/final_adapter" ;;
      infer_sdpo) POLICY_PATH="$SDPO_OUTPUT/final_adapter" ;;
      infer_dehall) POLICY_PATH="$DEHALL_OUTPUT/final_adapter" ;;
    esac
    validate_state adapter "$SFT_PATH"
    if [[ "$STAGE" != infer_sft ]]; then
      validate_state adapter "$POLICY_PATH"
      INFERENCE_CMD+=(--reference_adapter_path "$SFT_PATH")
    fi
    OUTPUT="$EVAL_ROOT/${STAGE#infer_}/$EVAL_SPLIT"
    fresh_output "$OUTPUT"
    run "${INFERENCE_CMD[@]}" \
      --adapter_path "$POLICY_PATH" --output_dir "$OUTPUT" --split "$EVAL_SPLIT" --tasks all
    ;;
esac
