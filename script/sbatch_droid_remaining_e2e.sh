#!/bin/bash
#SBATCH -J droid-remain-e2e
#SBATCH -p long
#SBATCH -N 16
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH -t 16:00:00
#SBATCH -o slurm-%x-%j.out

set -euo pipefail

ROOT_REPO="${ROOT_REPO:-/scratch/project/prj-02-phai-lab/lulin/fewshotWM}"
WANVA_ROOT="${WANVA_ROOT:-/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition}"
WANVA_PYTHON_BIN="${WANVA_PYTHON_BIN:-/scratch/project/prj-02-phai-lab/lulin/post/bin/python}"
COMPARE_PYTHON_BIN="${COMPARE_PYTHON_BIN:-/scratch/project/prj-02-phai-lab/lulin/lingbot/bin/python3.10}"
PROPOSE_PYTHON_BIN="${PROPOSE_PYTHON_BIN:-${COMPARE_PYTHON_BIN}}"
POST_BIN="${POST_BIN:-/scratch/project/prj-02-phai-lab/lulin/post/bin}"
DROID_TACC_ROOT="${DROID_TACC_ROOT:-/scratch/project/prj-02-phai-lab/lulin/droid_tacc}"
PRETRAINED_ROOT="${PRETRAINED_ROOT:-/scratch/project/prj-02-phai-lab/lulin/fewshotWM/lingbotVA_base_ckpt}"
REFERENCE_DATASET_ROOT="${REFERENCE_DATASET_ROOT:-/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1}"
EXCLUDE_EPISODES_FILE="${EXCLUDE_EPISODES_FILE:-${ROOT_REPO}/propose/exclude_episode_ranges_1k.txt}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)_${SLURM_JOB_ID}}"
PIPELINE_ROOT="${PIPELINE_ROOT:-/scratch/project/prj-02-phai-lab/lulin/droid_object_remaining_pipeline_${RUN_TAG}}"
COMPARE_OUTPUT_DIR="${COMPARE_OUTPUT_DIR:-${PIPELINE_ROOT}/compare}"
PROPOSE_OUTPUTS_PARENT="${PROPOSE_OUTPUTS_PARENT:-${PIPELINE_ROOT}/propose_outputs}"
PROPOSE_OUTPUT_DIR="${PROPOSE_OUTPUT_DIR:-${PROPOSE_OUTPUTS_PARENT}/remaining_${RUN_TAG}}"
FINAL_DATASET_ROOT="${FINAL_DATASET_ROOT:-/scratch/project/prj-02-phai-lab/lulin/droid_object_remaining_lerobot_shards_${RUN_TAG}}"
REPO_ID_BASE="${REPO_ID_BASE:-droid_object_conditioned_remaining}"
NUM_EPISODES="${NUM_EPISODES:-}"
COMPARE_MODEL_PATH="${COMPARE_MODEL_PATH:-${ROOT_REPO}/qwen_cache}"
COMPARE_NUM_FRAMES="${COMPARE_NUM_FRAMES:-8}"
COMPARE_PRESENTATION_MODE="${COMPARE_PRESENTATION_MODE:-alternate}"
COMPARE_MAX_NEW_TOKENS="${COMPARE_MAX_NEW_TOKENS:-256}"
COMPARE_RETRY_MAX_NEW_TOKENS="${COMPARE_RETRY_MAX_NEW_TOKENS:-512}"
MAX_TRACK_FRAMES="${MAX_TRACK_FRAMES:-96}"
SEED="${SEED:-0}"
DISABLE_DINO_FALLBACK="${DISABLE_DINO_FALLBACK:-1}"
SKIP_COMPARE_STAGE="${SKIP_COMPARE_STAGE:-0}"
SKIP_PROPOSE_STAGE="${SKIP_PROPOSE_STAGE:-0}"
SKIP_CONVERT_STAGE="${SKIP_CONVERT_STAGE:-0}"
SKIP_EXTRACT_STAGE="${SKIP_EXTRACT_STAGE:-0}"
SKIP_ATTACH_STAGE="${SKIP_ATTACH_STAGE:-0}"
SKIP_VERIFY_STAGE="${SKIP_VERIFY_STAGE:-0}"
ALLOW_OVERWRITE="${ALLOW_OVERWRITE:-0}"

export PATH="${POST_BIN}:${PATH}"
export PYTHONFAULTHANDLER=1
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NUM_PROCS="${NUM_PROCS:-8}"
export NNODES="${NNODES:-${SLURM_NNODES:-16}}"
EXTRACT_CPUS_PER_TASK="${EXTRACT_CPUS_PER_TASK:-$(( (${SLURM_CPUS_PER_TASK:-32} + ${NUM_PROCS} - 1) / ${NUM_PROCS} ))}"
export MASTER_PORT="${MASTER_PORT:-29541}"
export MASTER_ADDR="${MASTER_ADDR:-$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)}"
export ROOT_REPO WANVA_ROOT WANVA_PYTHON_BIN COMPARE_PYTHON_BIN PROPOSE_PYTHON_BIN DROID_TACC_ROOT PRETRAINED_ROOT
export REFERENCE_DATASET_ROOT EXCLUDE_EPISODES_FILE PIPELINE_ROOT
export COMPARE_OUTPUT_DIR PROPOSE_OUTPUTS_PARENT PROPOSE_OUTPUT_DIR FINAL_DATASET_ROOT
export REPO_ID_BASE COMPARE_MODEL_PATH COMPARE_NUM_FRAMES COMPARE_PRESENTATION_MODE
export COMPARE_MAX_NEW_TOKENS COMPARE_RETRY_MAX_NEW_TOKENS MAX_TRACK_FRAMES SEED
export DISABLE_DINO_FALLBACK
export EXTRACT_CPUS_PER_TASK

echo "Working directory: $PWD"
echo "Started at: $(date)"
echo "ROOT_REPO=${ROOT_REPO}"
echo "WANVA_ROOT=${WANVA_ROOT}"
echo "WANVA_PYTHON_BIN=${WANVA_PYTHON_BIN}"
echo "COMPARE_PYTHON_BIN=${COMPARE_PYTHON_BIN}"
echo "PROPOSE_PYTHON_BIN=${PROPOSE_PYTHON_BIN}"
echo "DROID_TACC_ROOT=${DROID_TACC_ROOT}"
echo "EXCLUDE_EPISODES_FILE=${EXCLUDE_EPISODES_FILE}"
echo "PIPELINE_ROOT=${PIPELINE_ROOT}"
echo "PROPOSE_OUTPUT_DIR=${PROPOSE_OUTPUT_DIR}"
echo "FINAL_DATASET_ROOT=${FINAL_DATASET_ROOT}"
echo "MASTER_ADDR=${MASTER_ADDR}"
echo "MASTER_PORT=${MASTER_PORT}"
echo "NNODES=${NNODES}"
echo "NUM_PROCS=${NUM_PROCS}"
echo "EXTRACT_CPUS_PER_TASK=${EXTRACT_CPUS_PER_TASK}"

mkdir -p "${PIPELINE_ROOT}" "${PROPOSE_OUTPUTS_PARENT}"

if [[ "${ALLOW_OVERWRITE}" != "1" ]]; then
  if [[ -e "${FINAL_DATASET_ROOT}" ]]; then
    echo "Refusing to overwrite existing FINAL_DATASET_ROOT=${FINAL_DATASET_ROOT}"
    exit 1
  fi
  if [[ -e "${PROPOSE_OUTPUT_DIR}" ]]; then
    echo "Refusing to overwrite existing PROPOSE_OUTPUT_DIR=${PROPOSE_OUTPUT_DIR}"
    exit 1
  fi
fi

if [[ -z "${NUM_EPISODES}" ]]; then
  NUM_EPISODES="$("${WANVA_PYTHON_BIN}" - <<'PY'
import os
import sys
from pathlib import Path

root_repo = Path(os.environ["ROOT_REPO"])
if str(root_repo) not in sys.path:
    sys.path.insert(0, str(root_repo))

from propose.droid_tacc_dataset import filter_episodes_by_exclusion_files, list_droid_tacc_episodes

droid_tacc_root = Path(os.environ["DROID_TACC_ROOT"])
exclude_file = Path(os.environ["EXCLUDE_EPISODES_FILE"])
episodes = list_droid_tacc_episodes(droid_tacc_root)
remaining = filter_episodes_by_exclusion_files(episodes, [exclude_file])
print(len(remaining))
PY
)"
fi

if [[ "${NUM_EPISODES}" -le 0 ]]; then
  echo "Computed NUM_EPISODES=${NUM_EPISODES}; nothing to process."
  exit 1
fi

export NUM_EPISODES
echo "NUM_EPISODES=${NUM_EPISODES}"

if [[ "${SKIP_COMPARE_STAGE}" != "1" ]]; then
  echo "=== Stage 1: compare ==="
  srun --nodes="${NNODES}" --ntasks="${NNODES}" --ntasks-per-node=1 \
    env PYTHON_BIN="${COMPARE_PYTHON_BIN}" \
    "${ROOT_REPO}/compare/run_qwen3vl_exterior_compare_ddp.sh" \
      --model-path "${COMPARE_MODEL_PATH}" \
      --droid-tacc-root "${DROID_TACC_ROOT}" \
      --output-dir "${COMPARE_OUTPUT_DIR}" \
      --num-episodes "${NUM_EPISODES}" \
      --sample-mode first \
      --presentation-mode "${COMPARE_PRESENTATION_MODE}" \
      --seed "${SEED}" \
      --num-frames "${COMPARE_NUM_FRAMES}" \
      --max-new-tokens "${COMPARE_MAX_NEW_TOKENS}" \
      --retry-max-new-tokens "${COMPARE_RETRY_MAX_NEW_TOKENS}" \
      --exclude-episodes-file "${EXCLUDE_EPISODES_FILE}"
fi

COMPARE_RESULTS_CSV="${COMPARE_OUTPUT_DIR}/results.csv"
if [[ ! -f "${COMPARE_RESULTS_CSV}" ]]; then
  echo "Missing compare results csv: ${COMPARE_RESULTS_CSV}"
  exit 1
fi
export COMPARE_RESULTS_CSV

if [[ "${SKIP_PROPOSE_STAGE}" != "1" ]]; then
  echo "=== Stage 2: propose masks ==="
  PROPOSE_ARGS=(
    --compare-results-csv "${COMPARE_RESULTS_CSV}"
    --droid-tacc-root "${DROID_TACC_ROOT}"
    --num-episodes "${NUM_EPISODES}"
    --max-track-frames "${MAX_TRACK_FRAMES}"
    --output-dir "${PROPOSE_OUTPUT_DIR}"
  )
  if [[ "${DISABLE_DINO_FALLBACK}" == "1" ]]; then
    PROPOSE_ARGS+=(--disable-dino-fallback)
  fi
  srun --nodes="${NNODES}" --ntasks="${NNODES}" --ntasks-per-node=1 \
    env PYTHON_BIN="${PROPOSE_PYTHON_BIN}" \
    "${ROOT_REPO}/propose/run_vlm_sam3_target_object_on_compare_view_ddp.sh" \
    "${PROPOSE_ARGS[@]}"
fi

if [[ ! -d "${PROPOSE_OUTPUT_DIR}/masks" ]]; then
  echo "Missing propose masks dir: ${PROPOSE_OUTPUT_DIR}/masks"
  exit 1
fi

if [[ "${SKIP_CONVERT_STAGE}" != "1" ]]; then
  echo "=== Stage 3: convert to 16 LeRobot shards ==="
  mkdir -p "${FINAL_DATASET_ROOT}"
  srun --nodes="${NNODES}" --ntasks="${NNODES}" --ntasks-per-node=1 bash -lc '
    set -euo pipefail
    shard_id="$(printf "%03d" "${SLURM_PROCID}")"
    dataset_root="${FINAL_DATASET_ROOT}/shard-${shard_id}"
    "${WANVA_PYTHON_BIN}" "${WANVA_ROOT}/wan_va/scripts/convert_droid_tacc_to_lerobot.py" \
      --droid-tacc-root "${DROID_TACC_ROOT}" \
      --outputs-root "${PROPOSE_OUTPUTS_PARENT}" \
      --dataset-root "${dataset_root}" \
      --repo-id "${REPO_ID_BASE}_shard_${shard_id}" \
      --shard-rank "${SLURM_PROCID}" \
      --shard-count "${NNODES}"
  '
fi

if [[ "${SKIP_EXTRACT_STAGE}" != "1" ]]; then
  echo "=== Stage 4: extract latents ==="
  srun --nodes="${NNODES}" --ntasks="$((NNODES * NUM_PROCS))" --ntasks-per-node="${NUM_PROCS}" --cpus-per-task="${EXTRACT_CPUS_PER_TASK}" bash -lc '
    set -euo pipefail
    shard_id="$(printf "%03d" "${SLURM_NODEID}")"
    dataset_root="${FINAL_DATASET_ROOT}/shard-${shard_id}"
    "${WANVA_PYTHON_BIN}" "${WANVA_ROOT}/wan_va/scripts/extract_lerobot_latents.py" \
      --dataset-root "${dataset_root}" \
      --pretrained-root "${PRETRAINED_ROOT}" \
      --shard-rank "${SLURM_LOCALID}" \
      --shard-count "${NUM_PROCS}" \
      --device "cuda:${SLURM_LOCALID}"
  '
fi

if [[ "${SKIP_ATTACH_STAGE}" != "1" ]]; then
  echo "=== Stage 5: attach object metadata ==="
  srun --nodes="${NNODES}" --ntasks="${NNODES}" --ntasks-per-node=1 bash -lc '
    set -euo pipefail
    shard_id="$(printf "%03d" "${SLURM_PROCID}")"
    dataset_root="${FINAL_DATASET_ROOT}/shard-${shard_id}"
    "${WANVA_PYTHON_BIN}" "${WANVA_ROOT}/wan_va/scripts/attach_object_condition_to_latents.py" \
      --dataset-root "${dataset_root}"
  '
fi

if [[ "${SKIP_VERIFY_STAGE}" != "1" ]]; then
  echo "=== Stage 6: verify schema and sample payloads ==="
  "${WANVA_PYTHON_BIN}" - <<'PY'
import json
import os
from pathlib import Path

import torch

reference_root = Path(os.environ["REFERENCE_DATASET_ROOT"])
dataset_root = Path(os.environ["FINAL_DATASET_ROOT"])
nnodes = int(os.environ["NNODES"])

reference_info = json.loads((reference_root / "shard-000" / "meta" / "info.json").read_text())
reference_features = reference_info["features"]

total_episodes = 0
total_latent_files = 0
total_object_latents = 0
sample_object_payload = None

for shard_index in range(nnodes):
    shard_root = dataset_root / f"shard-{shard_index:03d}"
    info_path = shard_root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing info.json in {shard_root}")
    shard_features = json.loads(info_path.read_text())["features"]
    if shard_features != reference_features:
        raise ValueError(f"Feature schema mismatch in {shard_root}")

    if not (shard_root / "empty_emb.pt").exists():
        raise FileNotFoundError(f"Missing empty_emb.pt in {shard_root}")

    episodes_path = shard_root / "meta" / "episodes.jsonl"
    total_episodes += sum(1 for _ in episodes_path.open("r", encoding="utf-8"))

    latent_paths = sorted((shard_root / "latents").glob("chunk-*/*/episode_*.pth"))
    total_latent_files += len(latent_paths)

    object_paths = sorted(
        (shard_root / "latents").glob("chunk-*/observation.images.object_rgb_high/episode_*.pth")
    )
    total_object_latents += len(object_paths)
    if sample_object_payload is None and object_paths:
        sample_object_payload = torch.load(object_paths[0], weights_only=False)

if sample_object_payload is None:
    raise RuntimeError("Did not find any object latent payload to verify")

required_keys = {"latent", "text_emb", "source_frame_ids", "visibility", "confidence"}
missing_keys = required_keys.difference(sample_object_payload)
if missing_keys:
    raise ValueError(f"Sample object latent is missing keys: {sorted(missing_keys)}")

summary = {
    "final_dataset_root": str(dataset_root),
    "total_episodes": total_episodes,
    "total_latent_files": total_latent_files,
    "total_object_latents": total_object_latents,
    "sample_object_visibility_shape": list(sample_object_payload["visibility"].shape),
    "sample_object_confidence_shape": list(sample_object_payload["confidence"].shape),
    "sample_source_frame_ids": len(sample_object_payload["source_frame_ids"]),
}
print(json.dumps(summary, indent=2))
PY
fi

echo "DONE"
echo "Finished at: $(date)"
