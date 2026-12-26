#!/usr/bin/env bash
# Reproducible RunPod A100-80GB training script for GSLM2-6.5B-Chat LoRA SFT.
# Assumes ./setup.sh --skip-downloads has been run and dailytalk_spidr2_units.pt is ready.
# Peak VRAM: ~27 GB (bf16 + gradient checkpointing), ~90 min for 3 epochs (~$2.20 on RunPod A100-SXM4-80GB).

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${1:-$REPO_DIR/checkpoints/gslm2-6.5b}"
DATASET="${2:-$REPO_DIR/data/dailytalk_spidr2_units.pt}"
OUT_DIR="${3:-$REPO_DIR/checkpoints/gslm2-6.5b-chat-lora}"

LM_PY="${GSLM2_LM_PYTHON:-$REPO_DIR/.venv_lm/bin/python}"

echo "=== Training GSLM2-6.5B-Chat LoRA SFT ==="
echo "Model:   $MODEL_DIR"
echo "Dataset: $DATASET"
echo "Output:  $OUT_DIR"

PYTORCH_ALLOC_CONF=expandable_segments:True \
  "$LM_PY" -u "$REPO_DIR/training/train_chat_sft.py" \
    --model-dir "$MODEL_DIR" \
    --dataset "$DATASET" \
    --output-dir "$OUT_DIR" \
    --epochs 3 \
    --grad-accum 8 \
    --lr 1.0e-4 \
    --embed-lr 3.5e-4 \
    --lora-rank 32 \
    --lora-alpha 64.0 \
    --lora-dropout 0.05 \
    --max-seq-len 2048 \
    --eot-weight 1.5 \
    --eval-every 150 \
    --grad-checkpoint
