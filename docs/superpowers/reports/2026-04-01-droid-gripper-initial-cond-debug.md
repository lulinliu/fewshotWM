# DROID Gripper Initial-Condition Debug Report

Date: 2026-04-01

## Goal

Investigate why DROID conditioned i2av inference often predicts a half-open gripper at the start of the rollout even when GT gripper is fully closed.

## Root Cause

The issue is in the inference-only initial action conditioning path.

In `wan_va/wan_va_server.py`, the first action chunk previously used:

- normalized-space all-zero `action_cond`

For DROID, this is inconsistent with training semantics:

- training pads missing prefix actions in **raw action space** with `0`
- then applies quantile normalization

For the DROID gripper channel:

- `q01 = 0`
- `q99 = 1`

So:

- raw `0` -> normalized `-1`
- normalized `0` -> raw `0.5`

That means the old inference path was effectively forcing the first gripper token toward `0.5` instead of the training-consistent closed state `0.0`.

## Fix

Implemented in:

- `wan_va/wan_va_server.py`

Added:

- `VA_Server._get_initial_action_cond(...)`

New behavior:

- if `obs["state"]` is provided at first chunk, use `preprocess_action(obs["state"])`
- otherwise, build a raw-zero action tensor with shape `(action_dim, 1, action_per_frame)` and run it through `preprocess_action(...)`

Then `_infer(...)` now uses this helper for `frame_st_id == 0` instead of a normalized-space zero tensor.

## Tests

Added and passing:

- `tests/test_object_condition_server.py`
  - `test_get_initial_action_cond_uses_raw_zero_padding_when_state_missing`
  - `test_get_initial_action_cond_prefers_provided_state`

Verification run:

```bash
PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH \
PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition \
/scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest -q \
  tests/test_object_condition_server.py \
  tests/test_droid_conditioned_i2av.py \
  tests/test_infer_arg_wiring.py
```

Result:

- `24 passed`

## Real GPU Comparison

I ran a 1-GPU short-partition debug job and compared the new code against the previous full-run outputs on two episodes whose GT gripper stays closed at the beginning.

Run output:

- `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_i2av_gripper_debug_20260401-135328`

### Episode A

- `shard-006 / episode_000003`
- prompt: `Turn on the light switch.`

Gripper:

- previous MAE: `0.3698`
- new MAE: `0.3050`

First 10 gripper values:

- previous: `[0.5000, 0.5000, 0.5000, 0.5000, 0.3613, ...]`
- new: `[0.0000, 0.0000, 0.0000, 0.0000, 0.0273, ...]`
- GT: `[0.0000, 0.0000, 0.0000, 0.0000, 0.0000, ...]`

Pose:

- `rx` MAE worsened: `1.0222 -> 5.3342`

### Episode B

- `shard-011 / episode_000004`
- prompt: `Turn off the adapter switch`

Gripper:

- previous MAE: `0.2370`
- new MAE: `0.1215`

First 10 gripper values:

- previous: `[0.5000, 0.5000, 0.5000, 0.5000, 0.4238, ...]`
- new: `[0.0000, 0.0000, 0.0000, 0.0000, 0.0313, ...]`
- GT: `[0.0000, 0.0000, 0.0000, 0.0000, 0.0000, ...]`

Pose:

- `rx` MAE slightly improved: `3.9360 -> 3.8984`

## Conclusion

This confirms the half-open gripper bias was real and inference-induced.

What is now established:

- gripper column selection was **not** the problem for legacy 30D DROID sample shards
- the initial-condition mismatch between training and inference was a real bug
- fixing it materially improves early gripper behavior

What is **not** solved yet:

- overall action/video quality is still not fully good enough
- pose quality, especially `rx`, remains unstable and can still be very wrong

So the gripper issue was one real component of the problem, but not the only one.
