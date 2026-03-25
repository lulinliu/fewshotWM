#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="/home/zhiwenfan/.conda/envs/vsibench/bin/python"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"

"${PYTHON_BIN}" "${SCRIPT_DIR}/vlm_sam3_target_object_on_compare_view.py" "$@"
