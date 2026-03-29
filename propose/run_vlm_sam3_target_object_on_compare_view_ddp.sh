#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NUM_PROCS="${NUM_PROCS:-$(awk -F, '{print NF}' <<< "${CUDA_VISIBLE_DEVICES}")}"
NNODES="${NNODES:-${SLURM_NNODES:-1}}"
NODE_RANK="${NODE_RANK:-${SLURM_NODEID:-0}}"
MASTER_PORT="${MASTER_PORT:-29501}"

if [[ -n "${SLURM_JOB_NODELIST:-}" ]]; then
  MASTER_ADDR_DEFAULT="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
else
  MASTER_ADDR_DEFAULT="127.0.0.1"
fi
MASTER_ADDR="${MASTER_ADDR:-${MASTER_ADDR_DEFAULT}}"

exec "${PYTHON_BIN}" -m torch.distributed.run \
  --nnodes="${NNODES}" \
  --node_rank="${NODE_RANK}" \
  --nproc_per_node="${NUM_PROCS}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  "${SCRIPT_DIR}/vlm_sam3_target_object_on_compare_view.py" "$@"
