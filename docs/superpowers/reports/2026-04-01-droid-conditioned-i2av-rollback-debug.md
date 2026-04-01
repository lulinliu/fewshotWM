# DROID Conditioned I2AV Rollback Debug Report

## Goal

Understand why the conditioned DROID infer result shows temporal rollback / replay-like behavior, why the generated action sequence looked too short, and whether the issue is caused by infer-time rollout logic, training-time logic, or both.

## Scope

This report covers:

- 1-GPU debugging on the conditioned DROID infer path
- GT-vs-pred temporal alignment checks on the 64-sample subset
- training-side code inspection for time-axis mismatches
- infer-side fixes that were validated with tests

It does **not** claim that full multi-chunk imagined video rollout is solved end-to-end. Current evidence points to that path being only partially supported by the repo.

## Key Findings

### 1. Two views in generated video are expected

Training does not use a single camera. It concatenates:

- `observation.images.cam_high`
- `observation.images.cam_wrist`

into one latent canvas, so decoded video is expected to be `640x192`, not `320x192`.

Relevant code:

- [`wan_va/configs/va_droid_cfg.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/configs/va_droid_cfg.py)
- [`wan_va/dataset/lerobot_latent_dataset.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/dataset/lerobot_latent_dataset.py)

### 2. There was a real infer-side config bug: `action_per_frame`

The DROID training data actually uses action tensors shaped like:

- `(7, latent_frame_num, 4, 1)`

I re-verified this by loading the sample64 dataset with the current training loader.

But the base DROID config still said:

- `va_droid_cfg.action_per_frame = 16`

That value is not used by training, but it **is** used by infer/server cache allocation and action tensor sizing.

This mismatch was a real bug on the infer side.

Fix applied:

- [`wan_va/configs/va_droid_cfg.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/configs/va_droid_cfg.py)

Validation:

- [`tests/test_droid_conditioned_i2av.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/tests/test_droid_conditioned_i2av.py)
- [`tests/test_infer_arg_wiring.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/tests/test_infer_arg_wiring.py)
- [`tests/test_object_condition_server.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/tests/test_object_condition_server.py)

Result:

- `21 passed`

### 3. The original conditioned i2av runner was too short and stitched chunks incorrectly

The earlier offline runner only produced two meaningful action chunks:

- `action1.npy`
- `action3.npy`

and stitched overlapping latent chunks as if they were a clean long rollout. That directly explained:

- why action output looked too short
- why generated video showed replay-like rollback

The runner was updated so it now:

- produces `actions_all.npy`
- continues until it reaches the target latent length
- truncates to the GT latent horizon instead of stopping at two chunks

Relevant code:

- [`wan_va/scripts/droid_conditioned_i2av.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/scripts/droid_conditioned_i2av.py)

Validation:

- [`tests/test_droid_conditioned_i2av.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/tests/test_droid_conditioned_i2av.py)

## What Improved

After the infer-side fixes above, the best 1-GPU smoke run was:

- [`droid_conditioned_i2av_smoke_debug2_20260331-232219`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_conditioned_i2av_smoke_debug2_20260331-232219)

Observed improvements:

- `actions_all.npy` exists and has shape `(7, 10, 4)`
- generated video is `37` frames at `5 fps`
- GT video is `40` frames at `5 fps`

This is clearly better than the earlier 2-chunk / 29-frame behavior.

## Why Rollback Still Happens

There are still temporal rollback artifacts after the infer-side fixes above. The current evidence indicates that this is **not** primarily a training bug.

### A. The offline rollout was not matching the real eval client

I compared two cache-update patterns on a 1-GPU node:

1. Current offline runner style: pass only 4 raw frames into `_compute_kv_cache()`
2. Eval-style cache update: pass the full key-frame list implied by the returned action chunk

Observed result:

- 4-frame cache update advanced `frame_st_id` from `0 -> 2`
- eval-style cache update advanced `frame_st_id` from `0 -> 4`

This proves the original offline runner was underfeeding the cache relative to the real client protocol.

### B. But full multi-chunk imagined video rollout is still not a validated path in this repo

The strongest evidence is in the official eval client:

- [`evaluation/robotwin/eval_polict_client_openpi.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/evaluation/robotwin/eval_polict_client_openpi.py)

Important behavior there:

- `compute_kv_cache` is fed with executed key-frame observations
- subsequent policy usage is action-centric
- the saved visualization currently sets:
  - `imagined_video=None`

That means the repo’s official evaluation path does **not** rely on stitched multi-chunk imagined video as a validated metric/output stream.

So the replay / rollback is happening in a path that is currently more of a custom debug path than an officially exercised production path.

### C. Why the rollback artifact appears

Current interpretation:

- each `_infer()` predicts a local chunk
- the offline runner tries to stitch those local chunks into a single long video
- but the cache / observation protocol is designed mainly to support action rollout, not a fully validated long-horizon imagined video stream

That is why the generated long video can look locally plausible but still contain:

- repeated subsegments
- short backward jumps
- partial resets toward earlier content

## Training-Side Inspection Result

I checked whether training-side code likely explains the rollback.

What I found:

- the DROID training loader reshapes actions from dataset tensors directly
- training does **not** use `config.action_per_frame` to build action tensors
- infer/server **does** use `config.action_per_frame`

Relevant code:

- [`wan_va/dataset/lerobot_latent_dataset.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/dataset/lerobot_latent_dataset.py)
- [`wan_va/train.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/train.py)
- [`wan_va/wan_va_server.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/wan_va_server.py)

Conclusion:

- I do **not** currently have evidence that the rollback is caused by a training-time bug.
- I **do** have evidence that at least one infer-time config bug existed and has been fixed.

## Why I Did Not Launch a New 16x8 Retrain Yet

The request was to retrain the 1k model if training looked suspicious.

At this point, the evidence points more strongly to:

- infer-time config mismatch
- offline rollout mismatch
- unsupported / not-yet-validated long-horizon imagined video stitching

and **not** to a demonstrated training-time corruption bug.

Because of that, I did **not** submit a new 16-node x 8-GPU retrain yet. Launching a 128-GPU run before proving a training-side root cause would likely burn a lot of compute without addressing the rollback artifact.

## Files Changed In This Debug Pass

- [`wan_va/configs/va_droid_cfg.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/configs/va_droid_cfg.py)
- [`wan_va/scripts/droid_conditioned_i2av.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/scripts/droid_conditioned_i2av.py)
- [`wan_va/configs/va_droid_i2va.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/configs/va_droid_i2va.py)
- [`tests/test_droid_conditioned_i2av.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/tests/test_droid_conditioned_i2av.py)

## Recommended Next Step

If we want to continue, the highest-signal next step is:

1. Stop treating stitched multi-chunk imagined video as already-valid.
2. Either:
   - validate only the first predicted chunk against GT, or
   - build a rollout path that mirrors the real client protocol exactly and only then compare chunkwise predicted video to GT windows.
3. Keep action rollout as the primary trusted output stream until the long-horizon video path is validated.

## Verification Commands Run

Main test verification:

```bash
PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH \
PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition \
/scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest -q \
  tests/test_droid_conditioned_i2av.py \
  tests/test_infer_arg_wiring.py \
  tests/test_object_condition_server.py
```

Result:

- `21 passed`
