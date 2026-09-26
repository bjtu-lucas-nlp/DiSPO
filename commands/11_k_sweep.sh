#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEEDS=(1958 2027 3407 4561 5779)
METHODS=(sdpo dehall_sdpo)
REQUESTED_KS=(1 3 5 10 19)
MAX_NEGATIVES="$("${PYTHON_BIN}" - "${ARTIFACT_DIR}/manifest.json" <<'PY'
import json
import sys

manifest = json.load(open(sys.argv[1], encoding="utf-8"))
value = int(manifest.get("max_negatives", 0))
if value <= 0:
    raise SystemExit("manifest.max_negatives must be positive")
print(value)
PY
)"
KS=()
for k in "${REQUESTED_KS[@]}"; do
  if (( k <= MAX_NEGATIVES )); then
    KS+=("${k}")
  fi
done
if (( ${#KS[@]} == 0 )); then
  echo "ERROR: no requested K is supported by max_negatives=${MAX_NEGATIVES}" >&2
  exit 2
fi
echo "K sweep uses validation only; artifact max_negatives=${MAX_NEGATIVES}; K=${KS[*]}"
for seed in "${SEEDS[@]}"; do
  for method in "${METHODS[@]}"; do
    for k in "${KS[@]}"; do
      bash "${PROJECT_DIR}/commands/02_train.sh" "${method}" "${seed}" "${k}"
      bash "${PROJECT_DIR}/commands/05_evaluate_ranking.sh" "${method}" "${seed}" "${k}" validation
      bash "${PROJECT_DIR}/commands/03_generate_evaluate.sh" "${method}" "${seed}" "${k}" greedy validation
    done
  done
done
