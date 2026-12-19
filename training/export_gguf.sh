#!/usr/bin/env bash
# Merge SFT/GRPO adapter and quantize to Q4_K_M (plus optional Q6_K).
set -euo pipefail

ADAPTER="${1:-outputs/sft_adapter}"
OUT="${2:-outputs/gguf}"
BASE="${3:-unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit}"
PYTHON="${PYTHON:-.venv-train/bin/python}"

"$PYTHON" training/export_gguf.py \
  --adapter "$ADAPTER" \
  --base "$BASE" \
  --out "$OUT" \
  --methods q4_k_m q6_k

echo "GGUF artifacts in $OUT"
