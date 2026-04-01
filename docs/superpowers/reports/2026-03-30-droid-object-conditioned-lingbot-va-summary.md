# DROID Object-Conditioned LingBot-VA Summary

Date: 2026-03-30

## 1. What this project is doing

This project has three connected tracks:

1. Add object-conditioned training and inference to LingBot-VA.
2. Convert DROID-TACC into LingBot-VA-compatible LeRobot latent shards.
3. Run 7D DROID post-training and produce usable checkpoints.

The core idea is:

- use only episodes that really have object masks
- turn the selected exterior view into `cam_high`
- keep wrist as `cam_wrist`
- build `object_rgb_high` from the masked exterior video
- attach `visibility/confidence`
- feed object latents into the transformer as a causal condition-only stream

## 2. Current project status

### 2.1 Model / code status

The object-conditioned 7D DROID path is implemented in this worktree:

- `wan_va/dataset/droid_object_utils.py`
- `wan_va/scripts/convert_droid_tacc_to_lerobot.py`
- `wan_va/scripts/extract_lerobot_latents.py`
- `wan_va/scripts/attach_object_condition_to_latents.py`
- `wan_va/dataset/lerobot_latent_dataset.py`
- `wan_va/modules/model.py`
- `wan_va/train.py`
- `wan_va/wan_va_server.py`
- `wan_va/configs/va_droid_cfg.py`
- `wan_va/configs/va_droid_train_cfg.py`

### 2.2 1k training status

The 1k DROID branch has already completed the intended resume chain.

Important runs:

- base run:
  - `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_16n_5000step_20260327-004614`
- first resume run:
  - `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_resume_from_1000_20260329-145042`
- long resume run:
  - `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_long_resume_from_2000_20260330-015458`

The latest completed long resume job:

- job `62774`
- partition: `long`
- state: `COMPLETED`
- elapsed: `07:32:52`

The latest completed checkpoint on the successful branch is:

- `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_long_resume_from_2000_20260330-015458/checkpoints/checkpoint_step_3000`

Note:

- this run started from a saved point that already corresponded to effective global step `2000`
- so `checkpoint_step_3000` on this long resume branch corresponds to effective total training progress of about `5000` steps
- resume in this repo is model-weight resume, not full optimizer/state resume, so step numbers restart inside each new run

### 2.3 Remaining-data pipeline status

An end-to-end Slurm pipeline now exists for processing the remaining raw DROID data excluding the original `5000-5999` subset:

- `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/script/sbatch_droid_remaining_e2e.sh`

The exclusion manifest is:

- `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/propose/exclude_episode_ranges_1k.txt`

Current state:

- first long run `62966` failed during compare
  - root cause: `post` env does not contain `Qwen3VLForConditionalGeneration`
- current retry `63036`
  - partition: `long`
  - state when last checked: `PENDING (Resources)`

## 3. How object condition is added

The object condition path is:

1. `compare` picks the better exterior view.
2. `propose` builds object masks on that selected exterior view.
3. conversion builds `object_rgb_high` by masking the selected exterior RGB frames.
4. conversion computes per-frame:
   - `visibility`
   - `confidence`
5. VAE extraction produces object latents for `observation.images.object_rgb_high`.
6. attachment writes `visibility/confidence/source_frame_ids` back into object latent payloads.
7. dataset loader reads object latents into `object_dict`.
8. model embeds object latent patches with appended quality signals and inserts them as `object_clean` tokens.

Transformer sequence is expanded from 4 streams to 5:

1. `video_noisy`
2. `video_clean`
3. `object_clean`
4. `action_noisy`
5. `action_clean`

Object is condition-only:

- no object diffusion target
- no object output head
- object participates in attention and KV cache only as observed history

## 4. Current project flow

### 4.1 Data flow

```text
raw droid_tacc
  -> compare better exterior view
  -> propose object mask on selected exterior view
  -> convert to LeRobot shard dataset
  -> extract VAE latents
  -> attach object visibility/confidence
  -> train / resume / infer
```

### 4.2 Environment split

This is important.

Use `lingbot` env for compare/propose:

- `/scratch/project/prj-02-phai-lab/lulin/lingbot/bin/python3.10`

Reason:

- it contains the Qwen3-VL / SAM3 stack

Use `post` env for Wan-VA training / latent utilities / plotting:

- `/scratch/project/prj-02-phai-lab/lulin/post/bin/python`

Reason:

- it is the environment used for the DROID LingBot-VA training path

Current known gotcha:

- the end-to-end remaining-data script currently uses one `PYTHON_BIN` for all stages
- if that is set to `post`, compare fails
- if that is set to `lingbot`, compare should work, but the later Wan-VA stages still need continued validation under that choice
- the cleaner long-term fix is to split the script into:
  - `COMPARE_PYTHON_BIN`
  - `WANVA_PYTHON_BIN`

## 5. Data processing commands

### 5.1 End-to-end remaining-data pipeline

Script:

- `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/script/sbatch_droid_remaining_e2e.sh`

Purpose:

- process raw `droid_tacc`
- exclude `5000-5999`
- run `compare -> propose -> convert -> extract -> attach -> verify`

Example for about 20k remaining episodes on `long`, `12` nodes:

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM

NUM_EPISODES=20000 \
PYTHON_BIN=/scratch/project/prj-02-phai-lab/lulin/lingbot/bin/python3.10 \
PIPELINE_ROOT=/scratch/project/prj-02-phai-lab/lulin/droid_object_remaining_pipeline_20k \
FINAL_DATASET_ROOT=/scratch/project/prj-02-phai-lab/lulin/droid_object_remaining_lerobot_shards_20k \
sbatch --partition=long --nodes=12 --time=16:00:00 script/sbatch_droid_remaining_e2e.sh
```

Outputs:

- intermediate pipeline outputs:
  - `/scratch/project/prj-02-phai-lab/lulin/droid_object_remaining_pipeline_20k`
- final latent shards:
  - `/scratch/project/prj-02-phai-lab/lulin/droid_object_remaining_lerobot_shards_20k`

### 5.2 Compare-only

Purpose:

- choose better exterior view before propose

Example:

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM

srun --nodes=12 --ntasks=12 --ntasks-per-node=1 \
  PYTHON_BIN=/scratch/project/prj-02-phai-lab/lulin/lingbot/bin/python3.10 \
  ./compare/run_qwen3vl_exterior_compare_ddp.sh \
    --model-path /scratch/project/prj-02-phai-lab/lulin/fewshotWM/qwen_cache \
    --droid-tacc-root /scratch/project/prj-02-phai-lab/lulin/droid_tacc \
    --output-dir /scratch/project/prj-02-phai-lab/lulin/droid_compare_remaining \
    --num-episodes 20000 \
    --sample-mode first \
    --presentation-mode alternate \
    --seed 0 \
    --num-frames 8 \
    --max-new-tokens 256 \
    --retry-max-new-tokens 512 \
    --exclude-episodes-file /scratch/project/prj-02-phai-lab/lulin/fewshotWM/propose/exclude_episode_ranges_1k.txt
```

### 5.3 Propose-only

Purpose:

- build target object masks on compare-selected exterior views

Example:

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM

srun --nodes=12 --ntasks=12 --ntasks-per-node=1 \
  PYTHON_BIN=/scratch/project/prj-02-phai-lab/lulin/lingbot/bin/python3.10 \
  ./propose/run_vlm_sam3_target_object_on_compare_view_ddp.sh \
    --compare-results-csv /scratch/project/prj-02-phai-lab/lulin/droid_compare_remaining/results.csv \
    --droid-tacc-root /scratch/project/prj-02-phai-lab/lulin/droid_tacc \
    --num-episodes 20000 \
    --max-track-frames 96 \
    --output-dir /scratch/project/prj-02-phai-lab/lulin/droid_propose_remaining \
    --disable-dino-fallback
```

### 5.4 Convert-only

Purpose:

- convert mask-backed DROID episodes into LeRobot shards

Example for one shard:

```bash
/scratch/project/prj-02-phai-lab/lulin/post/bin/python \
  /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/scripts/convert_droid_tacc_to_lerobot.py \
  --droid-tacc-root /scratch/project/prj-02-phai-lab/lulin/droid_tacc \
  --outputs-root /scratch/project/prj-02-phai-lab/lulin/droid_object_remaining_pipeline_20k/propose_outputs \
  --dataset-root /scratch/project/prj-02-phai-lab/lulin/droid_object_remaining_lerobot_shards_20k/shard-000 \
  --repo-id droid_object_conditioned_remaining_shard_000 \
  --shard-rank 0 \
  --shard-count 12
```

### 5.5 Extract-only

Purpose:

- encode LeRobot videos into VAE latents

Example for one shard / one local rank:

```bash
/scratch/project/prj-02-phai-lab/lulin/post/bin/python \
  /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/scripts/extract_lerobot_latents.py \
  --dataset-root /scratch/project/prj-02-phai-lab/lulin/droid_object_remaining_lerobot_shards_20k/shard-000 \
  --pretrained-root /scratch/project/prj-02-phai-lab/lulin/fewshotWM/lingbotVA_base_ckpt \
  --shard-rank 0 \
  --shard-count 8 \
  --device cuda:0
```

### 5.6 Attach-only

Purpose:

- attach `visibility/confidence` back into object latent payloads

```bash
/scratch/project/prj-02-phai-lab/lulin/post/bin/python \
  /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/scripts/attach_object_condition_to_latents.py \
  --dataset-root /scratch/project/prj-02-phai-lab/lulin/droid_object_remaining_lerobot_shards_20k/shard-000
```

## 6. Training commands

### 6.1 1-node smoke train

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

export PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH
export MASTER_PORT=29622

NGPU=1 CONFIG_NAME=droid_train bash script/run_va_posttrain.sh \
  --dataset-path /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1 \
  --empty-emb-path /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1/shard-000/empty_emb.pt \
  --pretrained-root /scratch/project/prj-02-phai-lab/lulin/fewshotWM/lingbotVA_base_ckpt \
  --save-root /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_smoke_$(date +%Y%m%d-%H%M%S) \
  --num-steps 10 \
  --batch-size 1 \
  --gradient-accumulation-steps 1 \
  --load-worker 0 \
  --dataset-init-worker 1 \
  --enable-wandb false
```

### 6.2 16-node base post-train

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

RUN_TAG=$(date +%Y%m%d-%H%M%S) \
MASTER_PORT=29681 \
SAVE_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_16n_5000step_${RUN_TAG} \
DATASET_PARENT=/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1 \
EMPTY_EMB=/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1/shard-000/empty_emb.pt \
PRETRAINED_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/lingbotVA_base_ckpt \
NUM_STEPS=5000 \
SAVE_INTERVAL=500 \
BATCH_SIZE=1 \
GRAD_ACC_STEPS=1 \
LOAD_WORKER=2 \
DATASET_INIT_WORKER=1 \
ENABLE_WANDB=0 \
sbatch script/sbatch_droid_object_5000.sh
```

## 7. Resume training commands

### 7.1 Resume from base `checkpoint_step_1000`

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

RUN_TAG=$(date +%Y%m%d-%H%M%S) \
MASTER_PORT=29683 \
SAVE_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_resume_from_1000_${RUN_TAG} \
DATASET_PARENT=/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1 \
EMPTY_EMB=/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1/shard-000/empty_emb.pt \
PRETRAINED_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/lingbotVA_base_ckpt \
RESUME_FROM=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_16n_5000step_20260327-004614/checkpoints/checkpoint_step_1000 \
NUM_STEPS=4000 \
SAVE_INTERVAL=500 \
BATCH_SIZE=1 \
GRAD_ACC_STEPS=1 \
LOAD_WORKER=2 \
DATASET_INIT_WORKER=1 \
ENABLE_WANDB=0 \
sbatch --exclude=dgx042,dgx049 script/sbatch_droid_object_5000.sh
```

### 7.2 Long resume from effective global step 2000

This is the run that completed successfully.

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

RUN_TAG=$(date +%Y%m%d-%H%M%S) \
MASTER_PORT=29685 \
SAVE_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_long_resume_from_2000_${RUN_TAG} \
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

## 8. Inference commands

Current recommended checkpoint:

- `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_long_resume_from_2000_20260330-015458/checkpoints/checkpoint_step_3000`

### 8.1 Build an inference root from the finetuned transformer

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

### 8.2 Switch `attn_mode` for inference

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

### 8.3 Launch a 1-GPU DROID server

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

export PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH

NGPU=1 \
CONFIG_NAME=droid \
MASTER_PORT=29701 \
PORT=29536 \
PRETRAINED_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_infer_root_from_step3000 \
bash script/run_launch_va_server_sync.sh \
  --save_root /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_infer_vis
```

## 9. Current recommended artifacts

### 9.1 Training data

- 1k latent shards:
  - `/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1`

### 9.2 Best current checkpoint

- `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_long_resume_from_2000_20260330-015458/checkpoints/checkpoint_step_3000`

### 9.3 Existing plots

- concatenated loss plot:
  - `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_resume_from_1000_20260329-145042/loss_curves_concat_from_base1000.png`

## 10. Known issues / next steps

1. The remaining-data end-to-end script still needs a cleaner two-environment split.
   - `compare/propose` wants `lingbot`
   - `wan_va` stages usually want `post`

2. The remaining-data end-to-end script currently excludes the original `5000-5999` subset via a manifest file.
   - this is correct for “remaining raw data”
   - but if the exclusion policy changes later, only the manifest should need to change

3. The current 20k remaining-data job has not yet completed end-to-end.
   - `62966` failed because compare used the wrong Python env
   - `63036` is the retry with `lingbot` Python override and was pending resources when last checked

4. The 1k training branch is in good shape.
   - the long resume completed
   - the effective total 5000-step branch exists
   - inference can now use the `checkpoint_step_3000` transformer
