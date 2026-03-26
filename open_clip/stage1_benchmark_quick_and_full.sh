#!/bin/bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: bash stage1_benchmark_quick_and_full.sh <mimic_iv_ecg_path> [batch_size] [sampling_rate] [duration_sec] [variable_len(0|1)]"
  exit 1
fi

MIMIC_PATH="$1"
BATCH_SIZE="${2:-64}"
SAMPLING_RATE="${3:-500}"
DURATION_SEC="${4:-10}"
VARIABLE_LEN="${5:-0}"

VAR_LEN_FLAG=""
if [ "$VARIABLE_LEN" = "1" ]; then
  VAR_LEN_FLAG="--variable-ecg-length"
fi

RESULT_DIR="./logs/stage1_benchmark"
mkdir -p "$RESULT_DIR"

echo "[1/3] Running quick benchmark (sanity run)..."
python -m training.stage1_retrieval_benchmark \
  --mimic-iv-ecg-path "$MIMIC_PATH" \
  --sampling-rate "$SAMPLING_RATE" \
  --duration "$DURATION_SEC" \
  $VAR_LEN_FLAG \
  --epochs 1 \
  --batch-size "$BATCH_SIZE" \
  --workers 4 \
  --lr 1e-4 \
  --wd 0.1 \
  --precision amp \
  --max-train-steps-per-epoch 50 \
  --max-eval-steps 100 \
  --output "$RESULT_DIR/quick.json"

echo "[2/3] Running full benchmark..."
python -m training.stage1_retrieval_benchmark \
  --mimic-iv-ecg-path "$MIMIC_PATH" \
  --sampling-rate "$SAMPLING_RATE" \
  --duration "$DURATION_SEC" \
  $VAR_LEN_FLAG \
  --epochs 3 \
  --batch-size "$BATCH_SIZE" \
  --workers 4 \
  --lr 1e-4 \
  --wd 0.1 \
  --precision amp \
  --output "$RESULT_DIR/full.json"

echo "[3/3] Generating markdown summary..."
python -m training.summarize_stage1_benchmark \
  --quick "$RESULT_DIR/quick.json" \
  --full "$RESULT_DIR/full.json" \
  --output "$RESULT_DIR/summary.md"

echo "Done. Results:"
echo "  - $RESULT_DIR/quick.json"
echo "  - $RESULT_DIR/full.json"
echo "  - $RESULT_DIR/summary.md"
