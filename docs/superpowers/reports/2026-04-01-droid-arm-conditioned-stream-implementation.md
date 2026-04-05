# DROID Arm-Conditioned Stream Implementation Report

## Summary

This work adds a second clean visual condition stream for the robot arm on top of the existing object-conditioned DROID LingBot VA pipeline.

The final train/infer structure is now:

- main video stream: `cam_high + cam_wrist`
- object clean condition stream: `object_rgb_high`
- arm clean condition stream: `arm_rgb_high`
- action stream: 7D DROID action
- text: unchanged, still injected through the existing text cross-attention path

The arm stream is intentionally minimal:

- no `arm_visibility`
- no `arm_confidence`
- only `latents` and `frame_ids`

The arm stream follows the same causal policy as the object stream. It does not bypass the current clean-condition masking semantics.

## What Changed

### Data pipeline

Added a new augmentation script:

- [`wan_va/scripts/augment_lerobot_with_arm_stream.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/scripts/augment_lerobot_with_arm_stream.py)

This script:

- reads existing shard `meta/object_condition.jsonl`
- aligns `(source_episode_id, object_view)` to existing propose arm masks
- renders `arm_rgb_high = cam_high masked by propose arm mask`
- writes:
  - `videos/chunk-*/observation.images.arm_rgb_high/episode_*.mp4`
- updates shard `meta/info.json` to register:
  - `observation.images.arm_rgb_high`

Extended latent extraction support in:

- [`wan_va/scripts/extract_lerobot_latents.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/scripts/extract_lerobot_latents.py)

Arm latent payloads now mirror object latent frame alignment and include:

- `latent`
- `frame_ids`
- `source_frame_ids`

### Configs

Added arm-enabled configs:

- [`wan_va/configs/va_droid_arm_cfg.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/configs/va_droid_arm_cfg.py)
- [`wan_va/configs/va_droid_arm_train_cfg.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/configs/va_droid_arm_train_cfg.py)
- [`wan_va/configs/va_droid_arm_i2va.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/configs/va_droid_arm_i2va.py)

Registered names:

- `droid_arm`
- `droid_arm_train`
- `droid_arm_i2av`

The original object-only configs remain valid and unchanged in behavior.

### Dataloader

Extended:

- [`wan_va/dataset/lerobot_latent_dataset.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/dataset/lerobot_latent_dataset.py)

New behavior:

- `arm_video_key` is optional
- `_check_meta()` requires arm latents only when the config enables arm
- `_get_range_arm_latent_data()` loads arm latent files
- `_build_arm_condition_dict()` returns:
  - `latents`
  - `frame_ids`
- `__getitem__()` now returns `arm_dict` when available

Important:

- main video latent concat is unchanged
- `cam_high` and `cam_wrist` still concatenate along width
- object and arm are separate sequence streams, not spatially merged

### Model

Extended:

- [`wan_va/modules/model.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/modules/model.py)

New pieces:

- `arm_patch_embedding_mlp`
- `_build_arm_grid_id()`
- arm-aware `_build_sequence_metadata()`
- arm-aware `forward_train()`
- `arm_mode=True` support in infer-time `forward()`
- `create_empty_cache(..., arm_token_per_chunk=...)`

Training sequence is now:

1. noisy latent
2. clean latent
3. clean object
4. clean arm
5. noisy action
6. clean action

Masking semantics:

- arm is treated as another clean visual condition stream
- same chunk/frame causal policy as object
- no relaxed access relative to object

### Infer / server

Extended:

- [`wan_va/wan_va_server.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/wan_va_server.py)

New behavior:

- `_encode_arm_obs()`
- `_prepare_latent_input(..., arm_model_input=...)`
- `_compute_kv_cache()` now writes cache in order:
  1. latent
  2. object
  3. arm
  4. action
- `_reset()` now reserves arm cache tokens

Extended offline conditioned i2av runner:

- [`wan_va/scripts/droid_conditioned_i2av.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/scripts/droid_conditioned_i2av.py)

The sample loader now picks up optional:

- `arm_rgb_high`

and feeds it into `_compute_kv_cache()`.

### Script fixes

Updated training sbatch wrappers to respect `CONFIG_NAME` instead of hardcoding `droid_train`:

- [`script/sbatch_droid_object_5000.sh`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/script/sbatch_droid_object_5000.sh)
- [`script/sbatch_droid_object_5000_short.sh`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/script/sbatch_droid_object_5000_short.sh)

This makes the same training wrapper usable for:

- object-only runs
- arm-conditioned runs

## Debug Notes

### 1. Object-only compatibility

Main risk:

- adding arm support directly to the base DROID config would have broken existing object-only training

Resolution:

- keep `va_droid_cfg.arm_video_key = None`
- introduce separate arm-enabled configs

### 2. New arm module parameters and meta tensors

Main risk:

- `arm_patch_embedding_mlp` is new and not present in older checkpoints
- this caused a real infer-time failure when the new arm module remained on meta tensors during model load

Resolution:

- extend [`wan_va/modules/utils.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/modules/utils.py) so `load_transformer()` materializes:
  - `arm_patch_embedding_mlp`

### 3. Smoke validation strategy

I validated in this order:

1. test-only validation
2. sample64 arm-video augmentation
3. 1-GPU arm i2av smoke
4. shard-level arm latent extraction
5. 1-node 8-GPU training smoke
6. full 676-episode arm latent extraction

This caught the meta-tensor infer load issue before training time.

## Validation Results

### Unit / wiring tests

Verification command:

```bash
PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH \
PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition \
pytest -q \
  tests/test_droid_arm_condition_dataset.py \
  tests/test_droid_arm_condition_loader.py \
  tests/test_droid_arm_condition_model.py \
  tests/test_droid_arm_condition_server.py \
  tests/test_lerobot_object_dataset.py \
  tests/test_object_condition_model.py \
  tests/test_object_condition_server.py \
  tests/test_train_cli.py \
  tests/test_droid_conditioned_i2av.py \
  tests/test_infer_arg_wiring.py
```

Result:

- `57 passed in 24.84s`

Additional syntax checks:

```bash
bash -n script/sbatch_droid_object_5000.sh
bash -n script/sbatch_droid_object_5000_short.sh
python -m py_compile \
  wan_va/scripts/augment_lerobot_with_arm_stream.py \
  wan_va/scripts/droid_conditioned_i2av.py \
  wan_va/scripts/extract_lerobot_latents.py \
  wan_va/wan_va_server.py \
  wan_va/modules/model.py \
  wan_va/modules/utils.py \
  wan_va/dataset/lerobot_latent_dataset.py
```

Result:

- passed

### Augmented dataset outputs

Full training dataset with arm:

- [`/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v2_arm`](/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v2_arm)

Counts:

- arm videos: `676`
- arm latent segment files: `676`

Sample64 infer dataset with arm:

- [`/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm`](/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm)

Counts:

- arm videos: `64`

### Arm latent extraction logs

Full extraction log root:

- [`arm_latent_extract_20260401-174906`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/arm_latent_extract_20260401-174906)

Example logs:

- [`extract_shard_000.log`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/arm_latent_extract_20260401-174906/extract_shard_000.log)
- [`extract_shard_015.log`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/arm_latent_extract_20260401-174906/extract_shard_015.log)

Example processed counts:

- shard 000: `Processed 43 segments`
- shard 015: `Processed 42 segments`

### 1-GPU infer smoke

Run root:

- [`droid_arm_i2av_smoke_20260401-174815`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_i2av_smoke_20260401-174815)

Summary:

- [`summary.json`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_i2av_smoke_20260401-174815/summary.json)

Result:

- `num_jobs = 1`
- `num_ok = 1`
- `num_error = 0`

Artifacts:

- [`demo.mp4`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_i2av_smoke_20260401-174815/shard-000/episode_000000/demo.mp4)
- [`actions_all.npy`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_i2av_smoke_20260401-174815/shard-000/episode_000000/actions_all.npy)

Important note:

- this infer smoke uses the existing object-only checkpoint root:
  [`droid_1k_infer_root_from_step3000`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_infer_root_from_step3000)
- so the new arm embedder is randomly initialized at this stage
- this smoke proves wiring/runtime correctness, not final arm-conditioned quality

### 1-node 8-GPU train smoke

Run root:

- [`droid_arm_train_smoke_20260401-175153`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_train_smoke_20260401-175153)

Smoke setup:

- dataset path: single shard
  - [`shard-000`](/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v2_arm/shard-000)
- config: `droid_arm_train`
- GPUs: `1 node x 8 GPUs`
- steps: `10`

Observed losses:

- `step 0`: `latent_loss=0.3608`, `action_loss=7.6433`
- `step 1`: `latent_loss=0.3057`, `action_loss=6.9951`
- `step 7`: `latent_loss=0.3491`, `action_loss=3.9945`
- `step 8`: `latent_loss=0.3259`, `action_loss=3.0924`
- `step 9`: `latent_loss=0.2966`, `action_loss=1.9871`

Conclusion:

- training starts successfully
- arm dataloader path is exercised
- no shape or causal-mask crash
- action loss trends downward clearly over the smoke run

## Pipeline

### Build arm-augmented training dataset

1. copy the existing object-only shard dataset
2. render `arm_rgb_high` from `cam_high` plus propose arm masks
3. update `meta/info.json`
4. extract arm latents
5. train with `CONFIG_NAME=droid_arm_train`

### Build arm-augmented infer sample64 dataset

1. copy the existing sample64 dataset
2. render `arm_rgb_high`
3. run `CONFIG_NAME=droid_arm_i2av`

## Commands

### 1. Build arm-augmented full training dataset

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH \
PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition \
/scratch/project/prj-02-phai-lab/lulin/post/bin/python \
  wan_va/scripts/augment_lerobot_with_arm_stream.py \
  --src-dataset-root /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1 \
  --dst-dataset-root /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v2_arm \
  --propose-root /scratch/project/prj-02-phai-lab/lulin/fewshotWM/propose/outputs/subset1000_short_16nodes_full_masks
```

### 2. Extract arm latents for the full dataset

```bash
srun --immediate=60 -p short --nodes=1 --ntasks=1 --gres=gpu:H200:8 --time=00:45:00 bash -lc '
set -euo pipefail
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition
export PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH
export PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition
LOG_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/arm_latent_extract_$(date +%Y%m%d-%H%M%S)
mkdir -p "$LOG_ROOT"
for wave in 0 1; do
  pids=()
  for gpu in 0 1 2 3 4 5 6 7; do
    shard=$((wave * 8 + gpu))
    if [ "$shard" -ge 16 ]; then
      continue
    fi
    shard_dir=$(printf /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v2_arm/shard-%03d "$shard")
    log_path=$(printf %s/extract_shard_%03d.log "$LOG_ROOT" "$shard")
    CUDA_VISIBLE_DEVICES=$gpu /scratch/project/prj-02-phai-lab/lulin/post/bin/python \
      wan_va/scripts/extract_lerobot_latents.py \
      --dataset-root "$shard_dir" \
      --pretrained-root /scratch/project/prj-02-phai-lab/lulin/fewshotWM/lingbotVA_base_ckpt \
      --video-key observation.images.arm_rgb_high \
      --device cuda:0 > "$log_path" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
done
echo LOG_ROOT=$LOG_ROOT
'
```

### 3. 1-GPU infer smoke

```bash
srun --immediate=60 -p short --nodes=1 --ntasks=1 --gres=gpu:H200:1 --time=00:30:00 bash -lc '
set -euo pipefail
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition
export PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH
export PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition
export TOKENIZERS_PARALLELISM=false
RUN_DIR=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_i2av_smoke_$(date +%Y%m%d-%H%M%S)
/scratch/project/prj-02-phai-lab/lulin/post/bin/python \
  wan_va/scripts/run_droid_conditioned_i2av.py \
  --config-name droid_arm_i2av \
  --pretrained-root /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_infer_root_from_step3000 \
  --sample-root /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm \
  --episode-limit 1 \
  --save-root "$RUN_DIR"
echo RUN_DIR=$RUN_DIR
'
```

### 4. 1-node 8-GPU train smoke

```bash
srun --immediate=60 -p short --nodes=1 --ntasks=1 --gres=gpu:H200:8 --time=00:30:00 bash -lc '
set -euo pipefail
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition
export PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH
export PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition
export MASTER_PORT=29741
export WANVA_DISABLE_COMPILE=1
RUN_DIR=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_train_smoke_$(date +%Y%m%d-%H%M%S)
NGPU=8 CONFIG_NAME=droid_arm_train bash script/run_va_posttrain.sh \
  --dataset-path /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v2_arm/shard-000 \
  --empty-emb-path /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v2_arm/shard-000/empty_emb.pt \
  --pretrained-root /scratch/project/prj-02-phai-lab/lulin/fewshotWM/lingbotVA_base_ckpt \
  --save-root "$RUN_DIR" \
  --num-steps 10 \
  --batch-size 1 \
  --gradient-accumulation-steps 1 \
  --load-worker 0 \
  --dataset-init-worker 1 \
  --enable-wandb false
echo RUN_DIR=$RUN_DIR
'
```

### 5. 16-node long training command

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

RUN_TAG=$(date +%Y%m%d-%H%M%S) \
MASTER_PORT=29751 \
CONFIG_NAME=droid_arm_train \
SAVE_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_7d_arm_long_16n_${RUN_TAG} \
DATASET_PARENT=/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v2_arm \
EMPTY_EMB=/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v2_arm/shard-000/empty_emb.pt \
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

## Current Status

The arm-conditioned data, loader, model, server, and offline i2av runner are all implemented and validated.

What is already production-ready:

- arm dataset augmentation
- arm latent extraction
- train/infer config separation
- arm-aware dataloader
- arm-aware sequence construction and cache writes
- 1-GPU infer smoke
- 1-node 8-GPU train smoke

What still needs a real experiment:

- a full multi-node arm-conditioned training run
- arm-conditioned quality comparison against object-only baseline after training a checkpoint that has actually learned the new arm embedder
