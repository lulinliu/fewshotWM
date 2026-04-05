## DROID Object-Swap Counterfactual Sample64

### Goal

Build two internal-swap counterfactual versions of the arm-conditioned `sample64`
infer dataset:

- `near swap`
- `far swap`

For each target episode, keep:

- `cam_high`
- `cam_wrist`
- `arm_rgb_high`
- parquet `action`
- parquet `observation.state`

Swap together from an internal donor episode:

- `object_rgb_high`
- object latent files
- `meta/object_condition.jsonl`
- prompt text in `meta/episodes.jsonl`

### Source Dataset

- Base sample64 root:
  `/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm`
- Propose metadata root:
  `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/propose/outputs/subset1000_short_16nodes_full_masks`

### Materialized Swap Datasets

- Near swap:
  `/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm_objectswap_near`
- Far swap:
  `/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm_objectswap_far`

Both roots contain:

- `swap_summary.json`
- `swap_manifest.csv`

### Build Script

- Script:
  `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/scripts/build_objectswap_sample64.py`
- Tests:
  `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/tests/test_build_objectswap_sample64.py`

### Verification

#### Unit tests

```bash
PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH \
PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition \
pytest -q /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/tests/test_build_objectswap_sample64.py
```

Result:

- `3 passed`

#### Real-data checks

Verified on the materialized `near` root:

- `cam_high` unchanged
- `arm_rgb_high` unchanged
- `object_rgb_high` changed
- `episodes.jsonl` prompt swapped
- `object_condition.jsonl` donor metadata swapped

Example target:

- base: `shard-000 / episode_000000`
- base task: `Put the rubber band on the bottom of the cup`
- near donor task: `Put the yellow block in the drawer`
- base `source_episode_id`: `5021`
- near donor `source_episode_id`: `5231`

### Probe Infer Runs

Used latest arm infer root:

- `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_arm_infer_root_from_step3000`

#### Near swap probe

- Output root:
  `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_i2av_objectswap_near_probe1_20260402-135610`
- Result:
  - `num_jobs = 1`
  - `num_ok = 1`
  - `num_error = 0`

#### Far swap probe

- Output root:
  `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_i2av_objectswap_far_probe1_20260402-135715`
- Result:
  - `num_jobs = 1`
  - `num_ok = 1`
  - `num_error = 0`

Both probes produced:

- `summary.json`
- `results.csv`
- `shard-000/episode_000000/demo.mp4`

### Build Command

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition
export PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH
export PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

python wan_va/scripts/build_objectswap_sample64.py \
  --sample-root /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm \
  --propose-root /scratch/project/prj-02-phai-lab/lulin/fewshotWM/propose/outputs/subset1000_short_16nodes_full_masks \
  --near-root /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm_objectswap_near \
  --far-root /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm_objectswap_far
```

### Full64 Infer Command

Near swap:

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

RUN_TAG=$(date +%Y%m%d-%H%M%S) \
SAVE_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_i2av_objectswap_near_full64_${RUN_TAG} \
PRETRAINED_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_arm_infer_root_from_step3000 \
SAMPLE_ROOT=/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm_objectswap_near \
EPISODE_LIMIT=64 \
NUM_WORKERS=8 \
sbatch script/sbatch_droid_arm_conditioned_i2av_full_8gpu.sh
```

Far swap:

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

RUN_TAG=$(date +%Y%m%d-%H%M%S) \
SAVE_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_i2av_objectswap_far_full64_${RUN_TAG} \
PRETRAINED_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_arm_infer_root_from_step3000 \
SAMPLE_ROOT=/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm_objectswap_far \
EPISODE_LIMIT=64 \
NUM_WORKERS=8 \
sbatch script/sbatch_droid_arm_conditioned_i2av_full_8gpu.sh
```
