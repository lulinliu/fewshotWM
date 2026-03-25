#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="/home/zhiwenfan/.conda/envs/vsibench/bin/python"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6}"
NUM_PROCS="${NUM_PROCS:-$(awk -F, '{print NF}' <<< "${CUDA_VISIBLE_DEVICES}")}" 

exec "${PYTHON_BIN}" -m torch.distributed.run   --nproc_per_node="${NUM_PROCS}"   "${SCRIPT_DIR}/vlm_sam3_target_object_on_compare_view.py" "$@"
