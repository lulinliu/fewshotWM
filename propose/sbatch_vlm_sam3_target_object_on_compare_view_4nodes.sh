#!/bin/bash
#SBATCH -J propose_cmp3000
#SBATCH -p medium
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH -t 08:00:00
#SBATCH -o slurm-%x-%j.out

set -euo pipefail

echo "Workingdir: $PWD"
echo "Started at $(date)"
echo "Running job $SLURM_JOB_NAME"
echo "cpus per task: ${SLURM_CPUS_PER_TASK:-unset}"
echo "gres: ${SLURM_GRES:-unset}"
echo "ntasks: ${SLURM_NTASKS:-unset}"
echo "nodes: ${SLURM_JOB_NUM_NODES:-unset}"
echo "partition: ${SLURM_JOB_PARTITION:-unset}"

REPO_ROOT="${REPO_ROOT:-/scratch/project/prj-02-phai-lab/lulin/fewshotWM}"
PROPOSE_DIR="${REPO_ROOT}/propose"
COMPARE_DIR="${REPO_ROOT}/compare"
RUN_COMPARE_STAGE="${RUN_COMPARE_STAGE:-1}"
COMPARE_RESULTS_CSV="${COMPARE_RESULTS_CSV:-${REPO_ROOT}/compare/results/full/results.csv}"
COMPARE_OUTPUT_DIR="${COMPARE_OUTPUT_DIR:-${REPO_ROOT}/compare/results/compare_${SLURM_JOB_ID}}"
SUBSET_COMPARE_CSV="${SUBSET_COMPARE_CSV:-${REPO_ROOT}/compare/results/subset3000_first.csv}"
DROID_TACC_ROOT="${DROID_TACC_ROOT:-/scratch/project/prj-02-phai-lab/lulin/droid_tacc}"
PYTHON_BIN="${PYTHON_BIN:-python}"
COMPARE_MODEL_PATH="${COMPARE_MODEL_PATH:-${REPO_ROOT}/qwen_cache}"
NUM_EPISODES="${NUM_EPISODES:-3000}"
SAMPLE_MODE="${SAMPLE_MODE:-first}"
SEED="${SEED:-0}"
COMPARE_PRESENTATION_MODE="${COMPARE_PRESENTATION_MODE:-alternate}"
COMPARE_NUM_FRAMES="${COMPARE_NUM_FRAMES:-8}"
COMPARE_MAX_NEW_TOKENS="${COMPARE_MAX_NEW_TOKENS:-256}"
COMPARE_RETRY_MAX_NEW_TOKENS="${COMPARE_RETRY_MAX_NEW_TOKENS:-512}"
MAX_TRACK_FRAMES="${MAX_TRACK_FRAMES:-96}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/propose/outputs/subset3000_${SLURM_JOB_ID}}"
DISABLE_DINO_FALLBACK="${DISABLE_DINO_FALLBACK:-1}"

export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NUM_PROCS="${NUM_PROCS:-8}"
export NNODES="${NNODES:-${SLURM_NNODES:-4}}"
export MASTER_PORT="${MASTER_PORT:-29501}"
export MASTER_ADDR="${MASTER_ADDR:-$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)}"

echo "REPO_ROOT=${REPO_ROOT}"
echo "RUN_COMPARE_STAGE=${RUN_COMPARE_STAGE}"
echo "COMPARE_RESULTS_CSV=${COMPARE_RESULTS_CSV}"
echo "COMPARE_OUTPUT_DIR=${COMPARE_OUTPUT_DIR}"
echo "SUBSET_COMPARE_CSV=${SUBSET_COMPARE_CSV}"
echo "DROID_TACC_ROOT=${DROID_TACC_ROOT}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "MASTER_ADDR=${MASTER_ADDR}"
echo "MASTER_PORT=${MASTER_PORT}"
echo "NNODES=${NNODES}"
echo "NUM_PROCS=${NUM_PROCS}"

mkdir -p "$(dirname "${COMPARE_OUTPUT_DIR}")"
mkdir -p "$(dirname "${SUBSET_COMPARE_CSV}")"
mkdir -p "$(dirname "${OUTPUT_DIR}")"

if [[ "${RUN_COMPARE_STAGE}" == "1" ]]; then
  echo "Starting distributed compare stage"
  srun --nodes="${NNODES}" --ntasks="${NNODES}" --ntasks-per-node=1 \
    "${COMPARE_DIR}/run_qwen3vl_exterior_compare_ddp.sh" \
    --model-path "${COMPARE_MODEL_PATH}" \
    --droid-tacc-root "${DROID_TACC_ROOT}" \
    --output-dir "${COMPARE_OUTPUT_DIR}" \
    --num-episodes "${NUM_EPISODES}" \
    --sample-mode "${SAMPLE_MODE}" \
    --presentation-mode "${COMPARE_PRESENTATION_MODE}" \
    --seed "${SEED}" \
    --num-frames "${COMPARE_NUM_FRAMES}" \
    --max-new-tokens "${COMPARE_MAX_NEW_TOKENS}" \
    --retry-max-new-tokens "${COMPARE_RETRY_MAX_NEW_TOKENS}"
  COMPARE_RESULTS_CSV="${COMPARE_OUTPUT_DIR}/results.csv"
fi

"${PYTHON_BIN}" "${PROPOSE_DIR}/make_compare_subset.py" \
  --input-csv "${COMPARE_RESULTS_CSV}" \
  --output-csv "${SUBSET_COMPARE_CSV}" \
  --num-episodes "${NUM_EPISODES}" \
  --sample-mode "${SAMPLE_MODE}" \
  --seed "${SEED}"

RUN_ARGS=(
  --compare-results-csv "${SUBSET_COMPARE_CSV}"
  --droid-tacc-root "${DROID_TACC_ROOT}"
  --num-episodes "${NUM_EPISODES}"
  --max-track-frames "${MAX_TRACK_FRAMES}"
  --output-dir "${OUTPUT_DIR}"
)

if [[ "${DISABLE_DINO_FALLBACK}" == "1" ]]; then
  RUN_ARGS+=(--disable-dino-fallback)
fi

srun --nodes="${NNODES}" --ntasks="${NNODES}" --ntasks-per-node=1 \
  "${PROPOSE_DIR}/run_vlm_sam3_target_object_on_compare_view_ddp.sh" \
  "${RUN_ARGS[@]}"

echo "DONE"
echo "Finished at $(date)"
