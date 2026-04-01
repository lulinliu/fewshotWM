#!/usr/bin/env bash
#SBATCH --job-name=droid-infer-8gpu
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/slurm-%x-%j.out

set -euo pipefail

echo "Workingdir: $PWD"
echo "Started at $(date)"
echo "Running job $SLURM_JOB_NAME"
echo "cpus per task: $SLURM_CPUS_PER_TASK"
echo "nodes: $SLURM_NNODES"
echo "gres: ${SLURM_GRES:-unset}"
echo "JID $SLURM_JOB_ID on queue $SLURM_JOB_PARTITION"

export ROOT_DIR="/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition"
export PYTHON_BIN="/scratch/project/prj-02-phai-lab/lulin/post/bin/python"
export PATH="/scratch/project/prj-02-phai-lab/lulin/post/bin:${PATH}"

export CONFIG_NAME="${CONFIG_NAME:-droid}"
export PRETRAINED_ROOT="${PRETRAINED_ROOT:-${ROOT_DIR}/train_out/droid_1k_infer_root_from_step3000}"
export INFER_SAMPLE_ROOT="${INFER_SAMPLE_ROOT:-/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330}"
export RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)}"
export SAVE_ROOT="${SAVE_ROOT:-${ROOT_DIR}/train_out/droid_infer_8gpu_${RUN_TAG}}"
export BASE_PORT="${BASE_PORT:-29548}"
export BASE_MASTER_PORT="${BASE_MASTER_PORT:-29724}"
export HEALTH_RETRIES="${HEALTH_RETRIES:-120}"
export HEALTH_SLEEP_SECONDS="${HEALTH_SLEEP_SECONDS:-5}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

export PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

mkdir -p "${SAVE_ROOT}"

PIDS=()
HEALTHY_PORTS=()
PID_FILE="${SAVE_ROOT}/pids.txt"
: > "${PID_FILE}"

cleanup() {
  local pid
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
}

trap cleanup EXIT INT TERM

cd "${ROOT_DIR}"

echo "CONFIG_NAME=${CONFIG_NAME}"
echo "PRETRAINED_ROOT=${PRETRAINED_ROOT}"
echo "INFER_SAMPLE_ROOT=${INFER_SAMPLE_ROOT}"
echo "SAVE_ROOT=${SAVE_ROOT}"
echo "BASE_PORT=${BASE_PORT}"
echo "BASE_MASTER_PORT=${BASE_MASTER_PORT}"

for gpu_id in $(seq 0 7); do
  port=$((BASE_PORT + gpu_id))
  master_port=$((BASE_MASTER_PORT + gpu_id))
  gpu_save_root="${SAVE_ROOT}/gpu${gpu_id}"
  gpu_log="${gpu_save_root}/server.log"
  mkdir -p "${gpu_save_root}"

  (
    export CUDA_VISIBLE_DEVICES="${gpu_id}"
    NGPU=1 \
    CONFIG_NAME="${CONFIG_NAME}" \
    MASTER_PORT="${master_port}" \
    PORT="${port}" \
    PRETRAINED_ROOT="${PRETRAINED_ROOT}" \
    bash script/run_launch_va_server_sync.sh --save_root "${gpu_save_root}"
  ) > "${gpu_log}" 2>&1 &

  pid=$!
  PIDS+=("${pid}")
  echo "${pid}" >> "${PID_FILE}"
  echo "Launched GPU ${gpu_id} server on port ${port} with pid ${pid}"
done

for gpu_id in $(seq 0 7); do
  port=$((BASE_PORT + gpu_id))
  healthy=0
  for _ in $(seq 1 "${HEALTH_RETRIES}"); do
    if "${PYTHON_BIN}" - <<PY
import sys
import urllib.request

url = "http://127.0.0.1:${port}/healthz"
try:
    with urllib.request.urlopen(url, timeout=2) as resp:
        body = resp.read().decode("utf-8", errors="ignore")
    if body.strip() == "OK":
        sys.exit(0)
except Exception:
    pass
sys.exit(1)
PY
    then
      healthy=1
      HEALTHY_PORTS+=("${port}")
      echo "GPU ${gpu_id} server healthy on port ${port}"
      break
    fi
    sleep "${HEALTH_SLEEP_SECONDS}"
  done

  if [[ "${healthy}" -ne 1 ]]; then
    echo "Health check failed for GPU ${gpu_id} port ${port}"
    tail -n 80 "${SAVE_ROOT}/gpu${gpu_id}/server.log" || true
    exit 1
  fi
done

printf 'HEALTHY_PORTS=%s\n' "${HEALTHY_PORTS[*]}"
printf 'PID_FILE=%s\n' "${PID_FILE}"
echo "All 8 infer servers are healthy. Waiting on server processes."

wait "${PIDS[@]}"
