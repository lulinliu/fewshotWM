# DROID Closed-Loop Rollout Debug

Date: 2026-04-01

## Question

Why did the offline object-conditioned `i2av` runner produce rollbacks / replay-like video artifacts and poor action quality, even though LingBot VA is intended to work in a closed-loop style where new observations are re-fed into a shared vision/action latent space?

## Training-Side Semantics

The training path does **not** learn a purely open-loop video generator.

- Dataset:
  - [`wan_va/dataset/lerobot_latent_dataset.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/dataset/lerobot_latent_dataset.py)
- Trainer:
  - [`wan_va/train.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/train.py)
- Transformer:
  - [`wan_va/modules/model.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/modules/model.py)

Important facts:

1. Video latents are trained as noisy tokens plus clean conditional tokens.
2. Action tokens are trained the same way: noisy action tokens plus clean action-condition tokens.
3. Object condition is its own clean stream with:
   - object latents
   - visibility
   - confidence
4. The training action tensor for DROID is shaped as `C x F x 4 x 1`, meaning each latent frame is aligned with `4` action steps.
5. Sequence metadata explicitly interleaves:
   - noisy latent
   - clean latent condition
   - clean object condition
   - noisy action
   - clean action condition

So the model is trained with temporally aligned clean conditioning streams, not with arbitrarily short re-feed windows.

## Root Cause

The offline runner had two rollout mismatches relative to the training/client semantics.

File:
- [`wan_va/scripts/droid_conditioned_i2av.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/scripts/droid_conditioned_i2av.py)

### 1. KV-cache observation windows were too short

Old behavior:

- `build_kv_windows(..., raw_window=4)`
- After the first predicted chunk, the runner only re-fed `4` raw frames.

Why this is wrong:

- DROID uses `frame_chunk_size = 4`
- DROID uses `action_per_frame = 4`
- The model predicts one chunk over `4` latent frames, which corresponds to `16` raw action-aligned steps in this offline replay setting
- Re-feeding only `4` raw frames under-conditions the cache by a factor of `4`

This makes the cache advance as if a much shorter piece of history had occurred, which is consistent with replay/rollback artifacts.

### 2. Offline replay mixed GT observations with predicted action history

Old behavior:

- The runner read GT videos from the sample dataset
- But for `_compute_kv_cache()` it used the **previous predicted actions** as `state`

Why this is wrong:

- In a real closed-loop client, new observations come from executing the predicted action sequence
- In this offline replay runner, the observations are fixed GT observations from the dataset
- Therefore the physically consistent teacher-forced comparison is:
  - GT observations
  - GT action history for the same window

Using GT observations with predicted actions creates a mismatched state/observation pair and makes it harder to judge whether the model is failing or the replay harness is failing.

## Fixes

File:
- [`wan_va/scripts/droid_conditioned_i2av.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/scripts/droid_conditioned_i2av.py)

Implemented changes:

1. Added `data_path` to `EpisodeJob` so the runner can access the episode parquet.
2. Added `read_episode_actions()` to load GT action history from parquet.
3. Added `project_droid_actions_to_7d()` to apply the same legacy 30D -> 7D mapping used elsewhere.
4. Added `get_gt_state_chunk()` to reshape GT actions into the model's expected `C x F x action_per_frame` chunk layout.
5. Changed offline KV-cache windows from:
   - `raw_window = 4`
   to
   - `raw_window = frame_chunk_size * action_per_frame`
6. Changed offline replay state source from:
   - previous predicted action chunk
   to
   - GT action chunk from the same episode, when replaying against GT videos

## Tests

File:
- [`tests/test_droid_conditioned_i2av.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/tests/test_droid_conditioned_i2av.py)

Added coverage for:

- full raw-window scheduling
- legacy 30D -> 7D projection
- GT action chunk packing into `C x F x 4`
- runner passing GT state chunks into `_compute_kv_cache()`

Verification command:

```bash
PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH \
PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition \
/scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest -q \
  tests/test_droid_conditioned_i2av.py \
  tests/test_object_condition_server.py \
  tests/test_infer_arg_wiring.py
```

Result:

- `26 passed`

## GPU Validation

I ran a real 1-GPU compare on two episodes with the new runner and compared them to the previous full-run outputs.

Run directory:
- [`train_out/droid_i2av_closedloop_debug_20260401-141008`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_i2av_closedloop_debug_20260401-141008)

Summary:
- [`compare_summary.json`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_i2av_closedloop_debug_20260401-141008/compare_summary.json)

### Episode A

- `shard-006 / episode_000003`
- Prompt: `Turn on the light switch.`

MAE old -> new:

- `x`: `0.0796 -> 0.0514`
- `y`: `0.0835 -> 0.0175`
- `z`: `0.0237 -> 0.0517`
- `rx`: `1.0222 -> 0.9723`
- `ry`: `0.4718 -> 0.0752`
- `rz`: `0.1125 -> 0.0460`
- `gripper`: `0.3698 -> 0.1065`

Head of gripper trajectory:

- old: starts at `0.5`
- new: starts at `0.0`
- GT: starts at `0.0`

### Episode B

- `shard-011 / episode_000004`
- Prompt: `Turn off the adapter switch`

MAE old -> new:

- `x`: `0.1146 -> 0.0558`
- `y`: `0.0890 -> 0.0426`
- `z`: `0.0897 -> 0.0819`
- `rx`: `3.9360 -> 2.0050`
- `ry`: `0.1998 -> 0.0491`
- `rz`: `0.1427 -> 0.0511`
- `gripper`: `0.2370 -> 0.0493`

Head of gripper trajectory:

- old: starts at `0.5`
- new: starts at `0.0`
- GT: starts at `0.0`

## Conclusion

The main replay harness bug was on the **infer side**, not the training side.

The two biggest issues were:

1. underfeeding the KV cache with too-short observation windows
2. replaying GT observations with predicted action history

After fixing those, the offline runner gets materially closer to GT on both tested episodes, especially for:

- gripper
- `rx`
- `ry`
- `rz`

This does **not** prove the model is solved, but it does show the previous runner was substantially mis-specified for closed-loop-style replay.

## Next Work

If more improvement is needed, the next most useful checks are:

1. frame-level video monotonicity / rollback analysis on the new outputs
2. comparison of GT-teacher-forced replay vs predicted-action replay in the same harness
3. targeted qualitative review of full `64`-episode reruns with the fixed runner
