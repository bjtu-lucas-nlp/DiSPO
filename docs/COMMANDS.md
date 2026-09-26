# Training, calibration and evaluation

Run these commands in **Bash**, from the extracted repository root, in an activated environment. Run each training/calibration stage to successful completion before starting a dependent stage. These commands are an explicit fresh-run recipe; reproducing a particular historical table row requires that row's saved configuration, including SFT exposure and effective batch size.

## 1. Paths and dataset

Replace the two external paths with existing directories. They are not included in this release.

```bash
export MODEL_NAME=/path/to/Mistral-7B-Instruct-v0.3
export LEGACY_DATA_ROOT=/path/to/datasets
export DATASET=movielens
export SEED=1958
export GPU=0
export PYTHON_BIN=python

case "$DATASET" in
  movielens)    PROMPT_PATH="$PWD/prompts/movie.txt"; MAX_NEGATIVES=19 ;;
  yelp)         PROMPT_PATH="$PWD/prompts/restaurant.txt"; MAX_NEGATIVES=19 ;;
  amazon_book)  PROMPT_PATH="$PWD/prompts/book.txt"; MAX_NEGATIVES=19 ;;
  amazon_movie) PROMPT_PATH="$PWD/prompts/movie.txt"; MAX_NEGATIVES=3 ;;
  amazon_cd)    PROMPT_PATH="$PWD/prompts/music.txt"; MAX_NEGATIVES=3 ;;
  *) echo "Unknown DATASET" ;;
esac

export ARTIFACT_DIR="$PWD/artifacts/legacy_noise1_${DATASET}_prompt${SEED}_neg${SEED}"
export RUN_ROOT="$PWD/runs/mistral_${DATASET}"
export EVAL_ROOT="$PWD/outputs/mistral_${DATASET}/seed${SEED}"
export EXPERIMENT_DATASET="$DATASET"
SFT_RUN="$RUN_ROOT/sft/seed${SEED}"
DPO_RUN="$RUN_ROOT/dpo/seed${SEED}"
SDPO_RUN="$RUN_ROOT/sdpo/seed${SEED}"
export SFT_ADAPTER="$SFT_RUN/final_model"
mkdir -p "$EVAL_ROOT" logs
```

Do not replace underscores in these paths with `*`. Output directories must be distinct for different seeds, hyperparameters, models and protocols.

## 2. Materialize once

Skip materialization when reusing an already verified, unchanged artifact. Never rebuild it in place while training or evaluating.

```bash
python -u -m scripts.materialize_legacy_data \
  --dataset "$DATASET" \
  --legacy_data_root "$LEGACY_DATA_ROOT" \
  --prompt_path "$PROMPT_PATH" \
  --output_dir "$ARTIFACT_DIR" \
  --max_negatives "$MAX_NEGATIVES" \
  --noise_ratio 1 --test_protocol clean --seed "$SEED"

python -u -m scripts.validate_setup \
  --model_name "$MODEL_NAME" --artifact_dir "$ARTIFACT_DIR" \
  --max_response_length 256 --max_new_tokens 256
```

Require a successful preflight before training. `test_protocol=clean` selects the clean legacy test file; it does not replace the noise-ratio-1 training or validation splits.

## 3. SFT

Use a new `SFT_RUN` directory. This example trains three epochs. For a historical one-epoch SFT experiment, restore its recorded exposure consistently for all methods rather than mixing initializations.

```bash
CUDA_VISIBLE_DEVICES="$GPU" python -u -m scripts.sft \
  --model_name "$MODEL_NAME" --artifact_dir "$ARTIFACT_DIR" \
  --output_dir "$SFT_RUN" --run_name "${DATASET}_sft_seed${SEED}" \
  --seed "$SEED" --batch_size 4 --gradient_accumulation_steps 4 \
  --learning_rate 1e-5 --num_train_epochs 3 --eval_step 0.1 \
  --logging_steps 1 --no-logging_nan_inf_filter --save_total_limit 20 \
  --cutoff_len 2048 --max_prompt_length 1536 --max_response_length 256 \
  --lora_r 32 --lora_alpha 8 --lora_dropout 0.1 --load_in_4bit
```

The finished adapter is `SFT_RUN/final_model`. Preserve its `policy_manifest.json` and the parent `run_config.json`. Continued-SFT uses the same entry point with `--resume_adapter "$SFT_ADAPTER"` and a new output directory; it is a separate control, not checkpoint recovery.

## 4. DPO and S-DPO

Both start from the **same original SFT adapter**, not from one another. Each command below is a separate run. DPO uses exactly one preference negative; S-DPO uses three.

```bash
CUDA_VISIBLE_DEVICES="$GPU" python -u -m scripts.train \
  --model_name "$MODEL_NAME" --sft_adapter "$SFT_ADAPTER" \
  --artifact_dir "$ARTIFACT_DIR" --output_dir "$DPO_RUN" \
  --run_name "${DATASET}_dpo_k1_seed${SEED}" \
  --seed "$SEED" --neg_num 1 --beta 0.1 \
  --batch_size 4 --eval_batch_size 4 --gradient_accumulation_steps 4 \
  --learning_rate 1e-5 --num_train_epochs 3 --eval_step 0.1 \
  --logging_steps 1 --no-logging_nan_inf_filter --save_total_limit 20 \
  --cutoff_len 2048 --max_prompt_length 1536 --max_response_length 256 \
  --lambda_nll 0 --lambda_floor 0 --lambda_support 0 --support_source none \
  --preference_micro_batch_size 4 --cache_reference_logps \
  --load_in_4bit --gradient_checkpointing
```

```bash
CUDA_VISIBLE_DEVICES="$GPU" python -u -m scripts.train \
  --model_name "$MODEL_NAME" --sft_adapter "$SFT_ADAPTER" \
  --artifact_dir "$ARTIFACT_DIR" --output_dir "$SDPO_RUN" \
  --run_name "${DATASET}_sdpo_k3_seed${SEED}" \
  --seed "$SEED" --neg_num 3 --beta 0.1 \
  --batch_size 4 --eval_batch_size 4 --gradient_accumulation_steps 4 \
  --learning_rate 1e-5 --num_train_epochs 3 --eval_step 0.1 \
  --logging_steps 1 --no-logging_nan_inf_filter --save_total_limit 20 \
  --cutoff_len 2048 --max_prompt_length 1536 --max_response_length 256 \
  --lambda_nll 0 --lambda_floor 0 --lambda_support 0 --support_source none \
  --preference_micro_batch_size 4 --cache_reference_logps \
  --load_in_4bit --gradient_checkpointing
```

Finished preference adapters use `final_adapter`, not `final_model`. Changing batch size and gradient accumulation can change optimization; record both, even if their product is preserved. Do not change them partway through a resumed run.

## 5. SFT validation calibration

Recalibrate separately for each SFT initialization and artifact. This is full-slate scoring with fixed capacity 20, not candidate length-normalized scoring.

```bash
SFT_CAL_OUTPUT="$EVAL_ROOT/sft_calibration"
CUDA_VISIBLE_DEVICES="$GPU" python -u inference.py \
  --model_name "$MODEL_NAME" --adapter_path "$SFT_ADAPTER" \
  --artifact_dir "$ARTIFACT_DIR" --output_dir "$SFT_CAL_OUTPUT" \
  --split validation --tasks ranking --ks 1 3 5 10 --beta 0.1 \
  --score_batching prompt_slate --score_batch_size 20 \
  --cutoff_len 2048 --max_prompt_length 1536 --max_response_length 256 \
  --bootstrap_samples 10000 --seed "$SEED" --max_samples 0 --load_in_4bit

SFT_RANK_DIR="$SFT_CAL_OUTPUT/validation_candidate_ranking"
export MASS_CALIBRATION_JSON="$SFT_RANK_DIR/slate_mass_calibration.json"
python -u -m scripts.calibrate_slate_mass \
  --candidate_scores_jsonl "$SFT_RANK_DIR/candidate_scores.jsonl" \
  --ranking_metrics_json "$SFT_RANK_DIR/metrics.json" \
  --output_json "$MASS_CALIBRATION_JSON" --slate_size 20 --min_slate_size 19

MASS_BUDGET=$(python - "$MASS_CALIBRATION_JSON" "$DATASET" <<'PY'
import json, math, sys
with open(sys.argv[1], encoding="utf-8") as f:
    x = json.load(f)
assert x["coherent_prompt_slate_scoring_verified"] is True
assert x["split"] == "validation" and x["dataset"] == sys.argv[2]
assert x["slate_size"] == 20 and x["load_in_4bit"] is True
budget = float(x["mean_mass_nll_nats"])
assert math.isfinite(budget) and budget >= 0
print(repr(budget))
PY
)
export MASS_BUDGET
```

Do not train the dual-mass arm if calibration failed or `MASS_BUDGET` is empty. The v2 training entry point also verifies that the calibration is bound to the actual model, SFT adapter, artifact and scoring protocol; copying a number from another experiment is not sufficient.

## 6. DeHall-SDPO v2 and ablations

Set the intended run configuration explicitly. The following is a three-epoch, effective-batch-16 component-study recipe on one GPU. The separate MovieLens rank-weight sweep used other recorded batch settings; use its original configuration for exact replication, and do not pool it with unmatched ablations.

```bash
export BATCH_SIZE=1 EVAL_BATCH_SIZE=1 GRAD_ACCUM=16
export PREFERENCE_MICRO_BATCH_SIZE=20 MIN_SLATE_SIZE=19
export BETA=0.1 LEARNING_RATE=1e-5 DPO_EPOCHS=3
export EVAL_STEP=0.1 LOGGING_STEPS=1 SAVE_TOTAL_LIMIT=20
export CUTOFF_LEN=2048 MAX_PROMPT_LENGTH=1536 MAX_RESPONSE_LENGTH=256
export LAMBDA_RANK=0.03 LAMBDA_SUPPORT=0.03 RANK_TEMPERATURE=1.0
export DUAL_INIT=0.0 DUAL_LR=0.01 DUAL_MAX=100.0
export SUPPORT_WARMUP_STEPS=0
export SAMPLE_MAX_NEW_TOKENS=64 SAMPLE_TEMPERATURE=1.0 SAMPLE_TOP_P=0.9
export MASS_BUDGET_RULE=preserve_sft_validation_mean
export WANDB_PROJECT=""
unset TRAINER_RESUME SAMPLE_TOP_K

# Reproduce the declared observed-union diagnostic protocol.
unset SUPPORT_CATALOG_PATH SUPPORT_CATALOG_SCOPE
export ALLOW_OBSERVED_UNION_DIAGNOSTIC=1

ARM=dehall_v2_lpr_full_slate_dual_mass_full_slate
bash commands/20_train_v2.sh "$ARM" "$SEED"
```

`SAMPLE_TOP_K` is left unset here to preserve the existing launcher's inherited model-generation setting. Record the effective setting; use `SAMPLE_TOP_K=0` only as an explicitly chosen protocol change. Training nucleus rollouts are not the full-softmax ancestral experiment.

For an independently sourced external catalog, replace the catalog configuration above with:

```bash
export SUPPORT_CATALOG_PATH=/path/to/verified_ex_ante_catalog.json
export SUPPORT_CATALOG_SCOPE=authoritative_ex_ante
unset ALLOW_OBSERVED_UNION_DIAGNOSTIC
```

Use the following arm names to toggle modules. Keep common training settings fixed and use distinct output roots for different weights or catalog protocols.

| Arm | Prefix | LPR | Dual mass |
| --- | :---: | :---: | :---: |
| `sdpo_v2_compute_matched` | | | |
| `sdpo_v2_lpr_full_slate` | | yes | |
| `sdpo_v2_dual_mass_full_slate` | | | yes |
| `sdpo_v2_lpr_full_slate_dual_mass_full_slate` | | yes | yes |
| `dehall_v2_compute_matched` | yes | | |
| `dehall_v2_lpr_full_slate` | yes | yes | |
| `dehall_v2_dual_mass_full_slate` | yes | | yes |
| `dehall_v2_lpr_full_slate_dual_mass_full_slate` | yes | yes | yes |

For `lambda_rank=0`, use the arm **without LPR**, e.g. `dehall_v2_dual_mass_full_slate`; the positive-LPR arm deliberately rejects a zero rank weight. A weight sweep must use separate run roots, such as `runs/rank_sweep/lambda_003`, and the same initialization, calibration, training budget and catalog.

## 7. Evaluate a finished model

Set `ADAPTER`, `METHOD`, and the reference argument for the model to evaluate:

```bash
# SFT: omit the reference.
METHOD=sft
ADAPTER="$SFT_ADAPTER"
REFERENCE_ARGS=()

# Alternatively, DPO:
# METHOD=dpo_k1
# ADAPTER="$DPO_RUN/final_adapter"
# REFERENCE_ARGS=(--reference_adapter_path "$SFT_ADAPTER")

# Alternatively, S-DPO:
# METHOD=sdpo_k3
# ADAPTER="$SDPO_RUN/final_adapter"
# REFERENCE_ARGS=(--reference_adapter_path "$SFT_ADAPTER")

# Alternatively, DeHall-SDPO / a v2 ablation:
# METHOD="$ARM"
# ADAPTER="$RUN_ROOT/v2/$ARM/seed${SEED}/final_adapter"
# REFERENCE_ARGS=(--reference_adapter_path "$SFT_ADAPTER")

CATALOG_ARGS=()
if [[ -n "${SUPPORT_CATALOG_PATH:-}" ]]; then
  CATALOG_ARGS=(--catalog "$SUPPORT_CATALOG_PATH" --catalog_scope "$SUPPORT_CATALOG_SCOPE")
fi
SPLIT=validation
CUDA_VISIBLE_DEVICES="$GPU" python -u inference.py \
  --model_name "$MODEL_NAME" --adapter_path "$ADAPTER" \
  "${REFERENCE_ARGS[@]}" "${CATALOG_ARGS[@]}" \
  --artifact_dir "$ARTIFACT_DIR" --output_dir "$EVAL_ROOT/$METHOD/$SPLIT" \
  --split "$SPLIT" --tasks all --ks 1 3 5 10 --beta 0.1 \
  --score_batching prompt_slate --score_batch_size 20 \
  --cutoff_len 2048 --max_prompt_length 1536 --max_response_length 256 \
  --max_new_tokens 256 --diagnostic_micro_batch_size 1 \
  --temperature 1 --top_p 0.9 --top_k 0 \
  --bootstrap_samples 10000 --seed "$SEED" --max_samples 0 --load_in_4bit
```

This evaluation explicitly disables top-k truncation. Historical sample-10 results that inherited a different top-k setting are a different decoding protocol. Evaluate **every compared model** with the same settings. Set `SPLIT=test` only after validation-based choices are fixed; never relabel validation outputs as test.

The output root contains `inference_status.json`; require `completed: true`. Individual task directories contain their metrics and per-example records. Do not equate an existing directory with a completed evaluation, or delete provenance checks to reuse incompatible results.

## 8. Optional ancestral sample-100 check

Use the same subset for scoring and sampling. This diagnostic is additional to `--tasks all`, and a subset is not a full-split benchmark.

```bash
CUDA_VISIBLE_DEVICES="$GPU" python -u inference.py \
  --model_name "$MODEL_NAME" --adapter_path "$ADAPTER" \
  "${REFERENCE_ARGS[@]}" "${CATALOG_ARGS[@]}" \
  --artifact_dir "$ARTIFACT_DIR" \
  --output_dir "$EVAL_ROOT/$METHOD/ancestral100_subset" \
  --split validation --tasks ranking sample100 --ks 1 3 5 10 \
  --score_batching prompt_slate --score_batch_size 20 \
  --cutoff_len 2048 --max_prompt_length 1536 --max_response_length 256 \
  --max_new_tokens 256 --generation_return_batch_size 10 \
  --temperature 1 --top_p 1 --top_k 0 \
  --bootstrap_samples 10000 --seed "$SEED" --max_samples 256 --load_in_4bit
```

Use `python -m scripts.validate_slate_mass_sampling --help` for the bound comparison of candidate-score files and sample predictions. It checks canonical EOS-terminated token events; decoded aliases and unfinished generations require separate interpretation. `1 - Z_S` is outside-**slate** risk, not an equality for outside-catalog risk.

## 9. Checkpoint curves and training diagnostics

Evaluate real saved checkpoints without updating weights. First evaluate DPO including the shared SFT origin, then reuse the completed SFT origin for S-DPO:

```bash
STORY_ROOT="$EVAL_ROOT/training_story"
python -u scripts/evaluate_drift_checkpoints.py \
  --run_dir "$DPO_RUN" --sft_adapter "$SFT_ADAPTER" \
  --model_name "$MODEL_NAME" --artifact_dir "$ARTIFACT_DIR" \
  --output_dir "$STORY_ROOT/dpo" --seed "$SEED" --gpu "$GPU" \
  --max_checkpoints 6 --tasks ranking greedy --bootstrap_samples 10000 --execute

python -u scripts/evaluate_drift_checkpoints.py \
  --run_dir "$SDPO_RUN" --sft_adapter "$SFT_ADAPTER" \
  --model_name "$MODEL_NAME" --artifact_dir "$ARTIFACT_DIR" \
  --output_dir "$STORY_ROOT/sdpo" --sft_eval_dir "$STORY_ROOT/dpo/step_00000000" \
  --seed "$SEED" --gpu "$GPU" --max_checkpoints 6 \
  --tasks ranking greedy --bootstrap_samples 10000 --execute

python -u scripts/plot_training_story.py --figure problem \
  --dataset "$DATASET" --seed "$SEED" \
  --trajectory "$STORY_ROOT/dpo/checkpoint_trajectory.json" \
               "$STORY_ROOT/sdpo/checkpoint_trajectory.json" \
  --labels DPO S-DPO --output_dir "$STORY_ROOT/figures/problem"

python -u scripts/plot_training_story.py --figure logs \
  --dataset "$DATASET" --seed "$SEED" \
  --dpo_run "$DPO_RUN" --sdpo_run "$SDPO_RUN" \
  --output_dir "$STORY_ROOT/figures/logs"
```

`scripts/plot_research_figures.py` and `scripts/plot_training_story.py --figure motivation` support component results and rank-weight sweeps through an evidence registry. Use their `--help` and inspect `paper_figures/evidence.py` / `paper_figures/dynamics.py` for the required bindings. Missing or unmatched results must not be filled with fabricated zeros. Training reward/loss curves do not replace checkpoint measurements of free-generation validity.
