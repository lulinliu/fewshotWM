#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

"${PYTHON_BIN}" "${SCRIPT_DIR}/compare_exterior_views_qwen3vl.py" \
  --num-episodes 20 \
  --sample-mode first \
  --presentation-mode alternate \
  --seed 0 \
  "$@"
