#!/bin/bash
#SBATCH -J propose100
#SBATCH -p short
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH -t 04:00:00
#SBATCH -o slurm-%x-%j.out

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/project/prj-02-phai-lab/lulin/fewshotWM}"
PYTHON_BIN="${PYTHON_BIN:-/scratch/project/prj-02-phai-lab/lulin/lingbot/bin/python3.10}"
DROID_TACC_ROOT="${DROID_TACC_ROOT:-/scratch/project/prj-02-phai-lab/lulin/droid_tacc}"
BASE_EXCLUDE_FILE="${BASE_EXCLUDE_FILE:-${REPO_ROOT}/propose/exclude_episode_ranges_1k.txt}"
SKIP_NUM_REMAINING="${SKIP_NUM_REMAINING:-20000}"
NUM_EPISODES="${NUM_EPISODES:-100}"
SAMPLE_MODE="${SAMPLE_MODE:-first}"
SEED="${SEED:-0}"
COMPARE_MODEL_PATH="${COMPARE_MODEL_PATH:-${REPO_ROOT}/qwen_cache}"
COMPARE_PRESENTATION_MODE="${COMPARE_PRESENTATION_MODE:-alternate}"
COMPARE_NUM_FRAMES="${COMPARE_NUM_FRAMES:-8}"
COMPARE_MAX_NEW_TOKENS="${COMPARE_MAX_NEW_TOKENS:-256}"
COMPARE_RETRY_MAX_NEW_TOKENS="${COMPARE_RETRY_MAX_NEW_TOKENS:-512}"
MAX_TRACK_FRAMES="${MAX_TRACK_FRAMES:-96}"
DISABLE_DINO_FALLBACK="${DISABLE_DINO_FALLBACK:-1}"
ALLOW_OVERWRITE="${ALLOW_OVERWRITE:-0}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)_${SLURM_JOB_ID}}"
COMPARE_OUTPUT_DIR="${COMPARE_OUTPUT_DIR:-${REPO_ROOT}/compare/results/${RUN_TAG}}"
PROPOSE_OUTPUT_DIR="${PROPOSE_OUTPUT_DIR:-${REPO_ROOT}/propose/outputs/${RUN_TAG}}"
EXTRA_EXCLUDE_FILE="${EXTRA_EXCLUDE_FILE:-${REPO_ROOT}/compare/results/${RUN_TAG}_exclude_first${SKIP_NUM_REMAINING}_remaining.txt}"

export PYTHON_BIN
export REPO_ROOT
export DROID_TACC_ROOT
export BASE_EXCLUDE_FILE
export EXTRA_EXCLUDE_FILE
export SKIP_NUM_REMAINING
export PYTHONFAULTHANDLER=1
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NUM_PROCS="${NUM_PROCS:-8}"
export NNODES="${NNODES:-${SLURM_NNODES:-4}}"
export MASTER_PORT="${MASTER_PORT:-29631}"
export MASTER_ADDR="${MASTER_ADDR:-$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)}"

echo "Working directory: $PWD"
echo "Started at: $(date)"
echo "REPO_ROOT=${REPO_ROOT}"
echo "PYTHON_BIN=${PYTHON_BIN}"
echo "DROID_TACC_ROOT=${DROID_TACC_ROOT}"
echo "BASE_EXCLUDE_FILE=${BASE_EXCLUDE_FILE}"
echo "SKIP_NUM_REMAINING=${SKIP_NUM_REMAINING}"
echo "NUM_EPISODES=${NUM_EPISODES}"
echo "COMPARE_OUTPUT_DIR=${COMPARE_OUTPUT_DIR}"
echo "PROPOSE_OUTPUT_DIR=${PROPOSE_OUTPUT_DIR}"
echo "EXTRA_EXCLUDE_FILE=${EXTRA_EXCLUDE_FILE}"
echo "MASTER_ADDR=${MASTER_ADDR}"
echo "MASTER_PORT=${MASTER_PORT}"
echo "NNODES=${NNODES}"
echo "NUM_PROCS=${NUM_PROCS}"

mkdir -p "$(dirname "${EXTRA_EXCLUDE_FILE}")" "${COMPARE_OUTPUT_DIR}" "$(dirname "${PROPOSE_OUTPUT_DIR}")"

if [[ "${ALLOW_OVERWRITE}" != "1" ]]; then
  if [[ -e "${PROPOSE_OUTPUT_DIR}" ]]; then
    echo "Refusing to overwrite existing PROPOSE_OUTPUT_DIR=${PROPOSE_OUTPUT_DIR}"
    exit 1
  fi
  if [[ -e "${COMPARE_OUTPUT_DIR}/results.csv" ]]; then
    echo "Refusing to overwrite existing compare results in ${COMPARE_OUTPUT_DIR}"
    exit 1
  fi
fi

"${PYTHON_BIN}" - <<'PY'
import os
import sys
from pathlib import Path

repo_root = Path(os.environ["REPO_ROOT"])
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from propose.droid_tacc_dataset import (
    filter_episodes_by_exclusion_files,
    list_droid_tacc_episodes,
    normalize_episode_id,
)

droid_tacc_root = Path(os.environ["DROID_TACC_ROOT"])
base_exclude_file = Path(os.environ["BASE_EXCLUDE_FILE"])
extra_exclude_file = Path(os.environ["EXTRA_EXCLUDE_FILE"])
skip_num_remaining = int(os.environ["SKIP_NUM_REMAINING"])

episodes = list_droid_tacc_episodes(droid_tacc_root)
remaining = filter_episodes_by_exclusion_files(episodes, [base_exclude_file])
skip_rows = remaining[:skip_num_remaining]

extra_exclude_file.parent.mkdir(parents=True, exist_ok=True)
extra_exclude_file.write_text(
    "\n".join(normalize_episode_id(episode.episode_id) for episode in skip_rows) + "\n",
    encoding="utf-8",
)
print(
    f"Wrote {len(skip_rows)} remaining episode ids to {extra_exclude_file}",
    flush=True,
)
PY

if [[ ! -f "${EXTRA_EXCLUDE_FILE}" ]]; then
  echo "Failed to create EXTRA_EXCLUDE_FILE=${EXTRA_EXCLUDE_FILE}"
  exit 1
fi

echo "=== Stage 1: compare 100 remaining videos after 1k + first ${SKIP_NUM_REMAINING} remaining ==="
srun --nodes="${NNODES}" --ntasks="${NNODES}" --ntasks-per-node=1 \
  "${REPO_ROOT}/compare/run_qwen3vl_exterior_compare_ddp.sh" \
    --model-path "${COMPARE_MODEL_PATH}" \
    --droid-tacc-root "${DROID_TACC_ROOT}" \
    --output-dir "${COMPARE_OUTPUT_DIR}" \
    --num-episodes "${NUM_EPISODES}" \
    --sample-mode "${SAMPLE_MODE}" \
    --presentation-mode "${COMPARE_PRESENTATION_MODE}" \
    --seed "${SEED}" \
    --num-frames "${COMPARE_NUM_FRAMES}" \
    --max-new-tokens "${COMPARE_MAX_NEW_TOKENS}" \
    --retry-max-new-tokens "${COMPARE_RETRY_MAX_NEW_TOKENS}" \
    --exclude-episodes-file "${BASE_EXCLUDE_FILE}" \
    --exclude-episodes-file "${EXTRA_EXCLUDE_FILE}"

COMPARE_RESULTS_CSV="${COMPARE_OUTPUT_DIR}/results.csv"
if [[ ! -f "${COMPARE_RESULTS_CSV}" ]]; then
  echo "Missing compare results csv: ${COMPARE_RESULTS_CSV}"
  exit 1
fi

echo "=== Stage 2: propose masks on the selected 100 videos ==="
RUN_ARGS=(
  --compare-results-csv "${COMPARE_RESULTS_CSV}"
  --droid-tacc-root "${DROID_TACC_ROOT}"
  --num-episodes "${NUM_EPISODES}"
  --sample-mode "${SAMPLE_MODE}"
  --seed "${SEED}"
  --max-track-frames "${MAX_TRACK_FRAMES}"
  --output-dir "${PROPOSE_OUTPUT_DIR}"
)

if [[ "${DISABLE_DINO_FALLBACK}" == "1" ]]; then
  RUN_ARGS+=(--disable-dino-fallback)
fi

srun --nodes="${NNODES}" --ntasks="${NNODES}" --ntasks-per-node=1 \
  "${REPO_ROOT}/propose/run_vlm_sam3_target_object_on_compare_view_ddp.sh" \
  "${RUN_ARGS[@]}"

echo "Finished at: $(date)"
echo "COMPARE_OUTPUT_DIR=${COMPARE_OUTPUT_DIR}"
echo "PROPOSE_OUTPUT_DIR=${PROPOSE_OUTPUT_DIR}"
