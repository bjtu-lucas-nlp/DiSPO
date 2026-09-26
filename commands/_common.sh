#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_NAME="${MODEL_NAME:-${PROJECT_DIR}/../../../../llm/Mistral-7B-Instruct-v0.3}"
NEW_DATA_ROOT="${NEW_DATA_ROOT:-${PROJECT_DIR}/../../../new_datasets}"
ARTIFACT_DIR="${ARTIFACT_DIR:-${PROJECT_DIR}/artifacts/movielens_prompt1958_neg1958}"
RUN_ROOT="${RUN_ROOT:-${PROJECT_DIR}/runs/movielens_mistral}"
PROMPT_PATH="${PROMPT_PATH:-${PROJECT_DIR}/prompts/movie.txt}"
EXPERIMENT_DATASET="${EXPERIMENT_DATASET:-movielens_new}"
GPU="${GPU:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
