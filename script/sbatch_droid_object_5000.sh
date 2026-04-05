#!/usr/bin/env bash
#SBATCH --job-name=droid-obj-7d-5000
#SBATCH --partition=short
#SBATCH --nodes=16
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/slurm-%x-%j.out

set -euo pipefail

echo "Workingdir: $PWD"
echo "Started at $(date)"
echo "Running job $SLURM_JOB_NAME"
echo "cpus per task: $SLURM_CPUS_PER_TASK"
echo "ntasks: $SLURM_NTASKS"
echo "nodes: $SLURM_NNODES"
echo "gres: ${SLURM_GRES:-unset}"
echo "JID $SLURM_JOB_ID on queue $SLURM_JOB_PARTITION"

export ROOT_DIR="/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition"
PYTHON_BIN="/scratch/project/prj-02-phai-lab/lulin/post/bin/python"
export CONFIG_NAME="${CONFIG_NAME:-droid_train}"

export DATASET_PARENT="${DATASET_PARENT:-/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1}"
export EMPTY_EMB="${EMPTY_EMB:-/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1/shard-000/empty_emb.pt}"
export PRETRAINED_ROOT="${PRETRAINED_ROOT:-/scratch/project/prj-02-phai-lab/lulin/fewshotWM/lingbotVA_base_ckpt}"
export RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)}"
export SAVE_ROOT="${SAVE_ROOT:-${ROOT_DIR}/train_out/droid_object_7d_16n_5000step_save500_${RUN_TAG}}"
export NUM_STEPS="${NUM_STEPS:-5000}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-500}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export GRAD_ACC_STEPS="${GRAD_ACC_STEPS:-1}"
export LOAD_WORKER="${LOAD_WORKER:-2}"
export DATASET_INIT_WORKER="${DATASET_INIT_WORKER:-1}"
export ENABLE_WANDB="${ENABLE_WANDB:-0}"
export MASTER_PORT="${MASTER_PORT:-29681}"

mkdir -p "${SAVE_ROOT}"
mkdir -p "${ROOT_DIR}/train_out"

export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export PYTHONFAULTHANDLER=1
export HYDRA_FULL_ERROR=1
export WANVA_DISABLE_COMPILE="${WANVA_DISABLE_COMPILE:-1}"
export TOKENIZERS_PARALLELISM=false
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

WRAPPER_PATH="${SAVE_ROOT}/run_droid_train_save_interval.py"

cat > "${WRAPPER_PATH}" <<'PY'
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.environ["ROOT_DIR"])

from wan_va.configs import VA_CONFIGS
from wan_va.train import init_logger, run


def env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "y", "on"}


config_name = os.environ["CONFIG_NAME"]
config = VA_CONFIGS[config_name]
config.save_interval = int(os.environ["SAVE_INTERVAL"])

resume_from = os.environ.get("RESUME_FROM", "").strip() or None

args = SimpleNamespace(
    config_name=config_name,
    save_root=os.environ["SAVE_ROOT"],
    dataset_path=os.environ["DATASET_PARENT"],
    empty_emb_path=os.environ["EMPTY_EMB"],
    pretrained_root=os.environ["PRETRAINED_ROOT"],
    resume_from=resume_from,
    num_steps=int(os.environ["NUM_STEPS"]),
    batch_size=int(os.environ["BATCH_SIZE"]),
    gradient_accumulation_steps=int(os.environ["GRAD_ACC_STEPS"]),
    load_worker=int(os.environ["LOAD_WORKER"]),
    dataset_init_worker=int(os.environ["DATASET_INIT_WORKER"]),
    enable_wandb=env_flag("ENABLE_WANDB"),
)

init_logger()
run(args)
PY

cd "${ROOT_DIR}"

MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
export MASTER_ADDR

echo "MASTER_ADDR=${MASTER_ADDR}"
echo "MASTER_PORT=${MASTER_PORT}"
echo "SAVE_ROOT=${SAVE_ROOT}"
echo "CONFIG_NAME=${CONFIG_NAME}"
echo "NUM_STEPS=${NUM_STEPS}"
echo "SAVE_INTERVAL=${SAVE_INTERVAL}"
echo "LOAD_WORKER=${LOAD_WORKER}"
echo "DATASET_INIT_WORKER=${DATASET_INIT_WORKER}"
echo "ENABLE_WANDB=${ENABLE_WANDB}"
echo "OMP_NUM_THREADS=${OMP_NUM_THREADS}"

srun bash -lc '
  set -euo pipefail
  cd "'"${ROOT_DIR}"'"
  "'"${PYTHON_BIN}"'" -m torch.distributed.run \
    --nnodes="$SLURM_NNODES" \
    --nproc_per_node=8 \
    --node_rank="$SLURM_NODEID" \
    --master_addr="'"${MASTER_ADDR}"'" \
    --master_port="'"${MASTER_PORT}"'" \
    "'"${WRAPPER_PATH}"'" \
    2>&1 | tee "'"${SAVE_ROOT}"'/train_node${SLURM_NODEID}.log"
'

echo "DONE"
echo "Finished at $(date)"
