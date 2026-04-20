# DROID Object-Only Commands

This note records the current non-arm command set for the object-conditioned DROID pipeline.

These commands assume the current object-only setup:

- main video: `cam_high + cam_wrist`
- clean condition stream: `object_rgb_high`
- no arm-conditioned stream

## 1k Training From Base

Use [`script/sbatch_droid_object_5000.sh`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/script/sbatch_droid_object_5000.sh).

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

RUN_TAG=$(date +%Y%m%d-%H%M%S) \
MASTER_PORT=29692 \
SAVE_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_long_16n_3000step_${RUN_TAG} \
DATASET_PARENT=/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1 \
EMPTY_EMB=/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1/shard-000/empty_emb.pt \
PRETRAINED_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/lingbotVA_base_ckpt \
NUM_STEPS=3000 \
SAVE_INTERVAL=500 \
BATCH_SIZE=1 \
GRAD_ACC_STEPS=1 \
LOAD_WORKER=2 \
DATASET_INIT_WORKER=1 \
ENABLE_WANDB=0 \
sbatch --partition=long --nodes=16 --time=16:00:00 --exclude=dgx042,dgx049 script/sbatch_droid_object_5000.sh
```

## Resume Training

Resume still means loading transformer weights from a checkpoint root and starting a new training run.

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

RUN_TAG=$(date +%Y%m%d-%H%M%S) \
MASTER_PORT=29685 \
SAVE_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_long_resume_${RUN_TAG} \
DATASET_PARENT=/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1 \
EMPTY_EMB=/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1/shard-000/empty_emb.pt \
PRETRAINED_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/lingbotVA_base_ckpt \
RESUME_FROM=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_resume_from_1000_20260329-145042/checkpoints/checkpoint_step_1000 \
NUM_STEPS=3000 \
SAVE_INTERVAL=500 \
BATCH_SIZE=1 \
GRAD_ACC_STEPS=1 \
LOAD_WORKER=2 \
DATASET_INIT_WORKER=1 \
ENABLE_WANDB=0 \
sbatch --partition=long --nodes=16 --time=16:00:00 --exclude=dgx042,dgx049 script/sbatch_droid_object_5000.sh
```

## Infer Root Preparation

Current object-only infer uses a merged infer root built from the base checkpoint plus the trained transformer.

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

BASE_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/lingbotVA_base_ckpt
FINETUNE_CKPT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_long_resume_from_2000_20260330-015458/checkpoints/checkpoint_step_3000
INFER_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_infer_root_from_step3000

rm -rf "${INFER_ROOT}"
cp -a "${BASE_ROOT}" "${INFER_ROOT}"
rm -rf "${INFER_ROOT}/transformer"
cp -a "${FINETUNE_CKPT}/transformer" "${INFER_ROOT}/transformer"
```

Then update `attn_mode` for inference:

```bash
/scratch/project/prj-02-phai-lab/lulin/post/bin/python - <<'PY'
import json
from pathlib import Path

cfg = Path("/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_infer_root_from_step3000/transformer/config.json")
data = json.loads(cfg.read_text())
data["attn_mode"] = "torch"
cfg.write_text(json.dumps(data, indent=2) + "\n")
print("updated", cfg, "attn_mode=", data["attn_mode"])
PY
```

## 8-GPU Infer Server

Use [`script/sbatch_droid_infer_8gpu.sh`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/script/sbatch_droid_infer_8gpu.sh).

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

RUN_TAG=$(date +%Y%m%d-%H%M%S) \
SAVE_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_infer_8gpu_${RUN_TAG} \
PRETRAINED_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_infer_root_from_step3000 \
sbatch script/sbatch_droid_infer_8gpu.sh
```

## 1-GPU Conditioned I2AV Preview

This is the current object-only offline rendering path for a single sample episode.

```bash
srun --immediate=60 -p short --nodes=1 --ntasks=1 --gres=gpu:H200:1 --time=00:30:00 bash -lc '
set -euo pipefail
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition
export PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH
export PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition
export TOKENIZERS_PARALLELISM=false

RUN_DIR=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_conditioned_i2av_preview_$(date +%Y%m%d-%H%M%S)

/scratch/project/prj-02-phai-lab/lulin/post/bin/python \
  wan_va/scripts/run_droid_conditioned_i2av.py \
  --config-name droid_i2av \
  --pretrained-root /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_infer_root_from_step3000 \
  --sample-root /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330 \
  --episode-limit 1 \
  --save-root "$RUN_DIR"

echo "RUN_DIR=$RUN_DIR"
'
```

## 8-GPU Full Sample64 Conditioned I2AV

Use [`script/sbatch_droid_conditioned_i2av_full_8gpu.sh`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/script/sbatch_droid_conditioned_i2av_full_8gpu.sh).

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

RUN_TAG=$(date +%Y%m%d-%H%M%S) \
SAVE_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_conditioned_i2av_full_8gpu_${RUN_TAG} \
PRETRAINED_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_infer_root_from_step3000 \
SAMPLE_ROOT=/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330 \
EPISODE_LIMIT=64 \
sbatch script/sbatch_droid_conditioned_i2av_full_8gpu.sh
```

## Current Sample64 Root

The infer-ready 64-episode sample root used by the current object-only rendering path is:

- [`droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330`](/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330)
