#!/bin/bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: bash stage1_safe_run.sh <mimic_iv_ecg_path> [initial_batch] [min_batch] [workers] [sampling_rate] [duration_sec] [variable_len(0|1)]"
  exit 1
fi

MIMIC_PATH="$1"
INITIAL_BATCH="${2:-64}"
MIN_BATCH="${3:-4}"
WORKERS="${4:-4}"
SAMPLING_RATE="${5:-500}"
DURATION_SEC="${6:-10}"
VARIABLE_LEN="${7:-0}"

VAR_LEN_FLAG=""
if [ "$VARIABLE_LEN" = "1" ]; then
  VAR_LEN_FLAG="--variable-ecg-length"
fi

python -m training.safe_stage1_runner \
  --mimic-iv-ecg-path "$MIMIC_PATH" \
  --initial-batch-size "$INITIAL_BATCH" \
  --min-batch-size "$MIN_BATCH" \
  --workers "$WORKERS" \
  --sampling-rate "$SAMPLING_RATE" \
  --duration "$DURATION_SEC" \
  $VAR_LEN_FLAG
