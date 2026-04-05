#!/usr/bin/env bash
# Closed-loop conditioned i2av runner on 4 nodes / 32 GPUs.
# Launches one worker per GPU via srun and merges outputs on the head node.

#SBATCH --job-name=droid-i2av-64-32g
#SBATCH --partition=short
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/slurm-%x-%j.out

set -euo pipefail

echo "Workingdir: $PWD"
echo "Started at $(date)"
echo "Running job ${SLURM_JOB_NAME:-bash}"
echo "cpus per task: ${SLURM_CPUS_PER_TASK:-unset}"
echo "nodes: ${SLURM_NNODES:-unset}"
echo "tasks per node: ${SLURM_NTASKS_PER_NODE:-unset}"
echo "gres: ${SLURM_GRES:-unset}"
echo "JID ${SLURM_JOB_ID:-unset} on queue ${SLURM_JOB_PARTITION:-unset}"

export ROOT_DIR="/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition"
export PYTHON_BIN="/scratch/project/prj-02-phai-lab/lulin/post/bin/python"
export PATH="/scratch/project/prj-02-phai-lab/lulin/post/bin:${PATH}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

export CONFIG_NAME="${CONFIG_NAME:-droid_arm_i2av}"
export STATE_SOURCE="${STATE_SOURCE:-predicted}"
export PRETRAINED_ROOT="${PRETRAINED_ROOT:-${ROOT_DIR}/train_out/droid_1k_arm_infer_root_from_step2000}"
export SAMPLE_ROOT="${SAMPLE_ROOT:-/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm}"
export EPISODE_LIMIT="${EPISODE_LIMIT:-64}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
export NUM_WORKERS="${NUM_WORKERS:-$(( ${SLURM_NNODES:-1} * ${GPUS_PER_NODE} ))}"
export RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)}"
export SAVE_ROOT="${SAVE_ROOT:-${ROOT_DIR}/train_out/droid_conditioned_i2av_full_32gpu_${RUN_TAG}}"

mkdir -p "${SAVE_ROOT}/workers"

cd "${ROOT_DIR}"

echo "CONFIG_NAME=${CONFIG_NAME}"
echo "STATE_SOURCE=${STATE_SOURCE}"
echo "PRETRAINED_ROOT=${PRETRAINED_ROOT}"
echo "SAMPLE_ROOT=${SAMPLE_ROOT}"
echo "EPISODE_LIMIT=${EPISODE_LIMIT}"
echo "NUM_WORKERS=${NUM_WORKERS}"
echo "SAVE_ROOT=${SAVE_ROOT}"

srun \
  --nodes="${SLURM_NNODES}" \
  --ntasks="${NUM_WORKERS}" \
  --ntasks-per-node="${GPUS_PER_NODE}" \
  --kill-on-bad-exit=1 \
  bash -lc '
    set -euo pipefail
    worker_root="${SAVE_ROOT}/workers/worker${SLURM_PROCID}"
    mkdir -p "${worker_root}"
    export CUDA_VISIBLE_DEVICES="${SLURM_LOCALID}"
    exec "${PYTHON_BIN}" \
      wan_va/scripts/run_droid_conditioned_i2av.py \
      --config-name "${CONFIG_NAME}" \
      --pretrained-root "${PRETRAINED_ROOT}" \
      --sample-root "${SAMPLE_ROOT}" \
      --episode-limit "${EPISODE_LIMIT}" \
      --num-workers "${NUM_WORKERS}" \
      --worker-index "${SLURM_PROCID}" \
      --state-source "${STATE_SOURCE}" \
      --save-root "${worker_root}"
  '

"${PYTHON_BIN}" - <<'PY'
import csv
import json
import os
from pathlib import Path

save_root = Path(os.environ["SAVE_ROOT"])
workers_root = save_root / "workers"
worker_dirs = sorted(path for path in workers_root.glob("worker*") if path.is_dir())

rows = []
worker_summaries = []
fieldnames = set()
for worker_dir in worker_dirs:
    summary_path = worker_dir / "summary.json"
    results_path = worker_dir / "results.jsonl"
    if summary_path.exists():
        worker_summaries.append(json.loads(summary_path.read_text()))
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(row)
            fieldnames.update(row.keys())

summary = {
    "save_root": str(save_root),
    "sample_root": os.environ["SAMPLE_ROOT"],
    "pretrained_root": os.environ["PRETRAINED_ROOT"],
    "config_name": os.environ["CONFIG_NAME"],
    "state_source": os.environ["STATE_SOURCE"],
    "num_workers": int(os.environ["NUM_WORKERS"]),
    "episode_limit": int(os.environ["EPISODE_LIMIT"]),
    "num_jobs": len(rows),
    "num_ok": sum(1 for row in rows if row.get("status") == "ok"),
    "num_error": sum(1 for row in rows if row.get("status") != "ok"),
    "worker_summaries": worker_summaries,
}

(save_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
with (save_root / "results.jsonl").open("w") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")
with (save_root / "results.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=sorted(fieldnames))
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
PY

echo "Merged worker outputs into ${SAVE_ROOT}"
