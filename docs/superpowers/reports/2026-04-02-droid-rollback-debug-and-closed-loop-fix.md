# DROID Rollback Debug And Closed-Loop Fix

Date: 2026-04-02

## Question

Why do conditioned i2av outputs show replay / rollback artifacts, and does the same issue appear in the predicted actions?

## Short Answer

Yes. The rollback is not only in the decoded video. It also appears in the predicted action sequence.

The strongest infer-side bug was in the offline closed-loop harness, not in the training graph:

- the first KV-cache window was too long
- it did not match the official LingBot VA closed-loop client semantics
- this caused the first cache update to advance by one latent frame too far
- that misalignment then fed both future video generation and future action generation

After fixing the harness to follow the official client more closely:

- action rollback improved substantially
- video rollback improved only slightly

This means the rollback problem has two layers:

1. a real infer-harness bug that corrupted both action and video rollout
2. a remaining open-loop video generation limitation that is not fully solved by the cache-window fix

## Code Paths Inspected

Official client semantics:

- [`eval_polict_client_openpi.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/evaluation/robotwin/eval_polict_client_openpi.py)

Offline runner:

- [`droid_conditioned_i2av.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/scripts/droid_conditioned_i2av.py)
- [`run_droid_conditioned_i2av.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/scripts/run_droid_conditioned_i2av.py)

Server cache semantics:

- [`wan_va_server.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/wan_va_server.py)

32-GPU rollout script:

- [`sbatch_droid_conditioned_i2av_full_32gpu.sh`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/script/sbatch_droid_conditioned_i2av_full_32gpu.sh)

Tests:

- [`test_droid_conditioned_i2av.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/tests/test_droid_conditioned_i2av.py)
- [`test_sbatch_droid_conditioned_i2av_32gpu_script.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/tests/test_sbatch_droid_conditioned_i2av_32gpu_script.py)

## Root Cause

### 1. The offline runner did not match the official closed-loop client

The official client consumes:

1. first observation
2. first infer
3. execute predicted actions
4. collect key frames
5. compute KV cache from the post-reset history

The old offline runner used a first cache window that was effectively too long for the DROID config:

- `frame_chunk_size = 4`
- `action_per_frame = 4`
- old first raw window behaved like `16`
- correct first raw window should be `(4 - 1) * 4 = 12`

Why this matters:

- on the first cache write, the server prepends `init_latent`
- if the cache window already covers 4 latent steps, the total advance becomes 5
- the next infer chunk then starts one latent step too far ahead
- that creates chunk-to-chunk temporal mismatch

### 2. The bug affected actions too, not just videos

I quantified rollback by matching:

- each predicted video frame to the nearest GT `cam_high` frame index
- each predicted action step to the nearest GT action step index

Rollback means those nearest GT indices decrease over time.

Before the fix, on the arm-conditioned full64 run:

- all 64 episodes had video rollback
- 60 / 64 episodes had action rollback

This is the strongest evidence that the bug was not only a decode / stitching artifact.

### 3. Why video rollback still remains after the fix

After the harness fix, action rollback improves a lot, but video rollback barely changes.

That suggests the remaining video artifact is not mostly from the first-window bug anymore.

The likely reason is that the imagined video path is still fundamentally more open-loop than the action path:

- actions are conditioned through corrected history and KV-cache state
- decoded video is still generated from predicted latent chunks, not rendered from executed environment observations

So the model can become more temporally consistent in action space without fully eliminating replay-like visual behavior in generated video space.

## Fix Applied

In [`droid_conditioned_i2av.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/scripts/droid_conditioned_i2av.py):

- `build_kv_windows(...)` now supports a shorter `first_raw_window`
- the first window is set to `(frame_chunk_size - 1) * action_per_frame`
- later windows remain full chunk windows
- cache state selection is explicit via `state_source`
- default `state_source` is now `predicted`

In [`run_droid_conditioned_i2av.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/scripts/run_droid_conditioned_i2av.py):

- added `--state-source {predicted,gt}`
- default is `predicted`

In the 32-GPU sbatch script:

- default `CONFIG_NAME=droid_arm_i2av`
- default `STATE_SOURCE=predicted`
- one worker per GPU via `srun`

## Verification

### Tests

Ran:

```bash
PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH \
PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition \
/scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest -q \
  tests/test_sbatch_droid_conditioned_i2av_32gpu_script.py \
  tests/test_droid_conditioned_i2av.py \
  tests/test_infer_arg_wiring.py \
  tests/test_object_condition_server.py
```

Result:

- `29 passed`

### 1-GPU smoke

Smoke run:

- [`droid_arm_i2av_closedloop_fix_smoke8_20260402-030711`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_i2av_closedloop_fix_smoke8_20260402-030711)

Key log evidence:

- `FRAME START ID` advances `0 -> 4 -> 8 -> 12 -> 16`
- `get KV cache obs: torch.Size([1, 48, 4, 12, 40])`

This is the expected corrected behavior.

### 4-node / 32-GPU full64 run

Job:

- `65144`

State:

- `COMPLETED`

Elapsed:

- `00:04:42`

Output root:

- [`droid_arm_conditioned_i2av_full_32gpu_20260402-031734`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_conditioned_i2av_full_32gpu_20260402-031734)

Slurm log:

- [`slurm-droid-i2av-64-32g-65144.out`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/slurm-droid-i2av-64-32g-65144.out)

## Quantitative Result

Comparison files:

- [`rollback_comparison_summary.json`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_conditioned_i2av_full_32gpu_20260402-031734/analysis/rollback_comparison_summary.json)
- [`rollback_comparison.csv`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_conditioned_i2av_full_32gpu_20260402-031734/analysis/rollback_comparison.csv)

Old run:

- [`droid_arm_conditioned_i2av_eval64_eval64_step2000_20260402-020405`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_conditioned_i2av_eval64_eval64_step2000_20260402-020405)

New run:

- [`droid_arm_conditioned_i2av_full_32gpu_20260402-031734`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_conditioned_i2av_full_32gpu_20260402-031734)

Summary:

- video rollback episodes: `64 -> 64`
- action rollback episodes: `60 -> 56`
- mean frame regressions: `10.03125 -> 10.03125`
- mean action regressions: `3.6875 -> 1.859375`
- mean frame big regressions: `7.15625 -> 6.96875`
- mean action big regressions: `2.40625 -> 1.09375`

Interpretation:

- the closed-loop fix clearly improves action consistency
- the same fix only marginally improves decoded video rollback

## Boundary Analysis

I also checked whether the remaining video rollback is mostly a chunk-boundary stitching problem.

Using the new full64 run:

- total video regressions: `642`
- regressions exactly on 4-frame boundaries: `167`
- boundary fraction: `0.2601`

This is almost identical to the naive boundary baseline of `0.25` for 4-frame chunks.

Interpretation:

- replay is **not** mainly concentrated at chunk seams
- it happens throughout chunks as well
- so the remaining issue is not just merge logic in [`merge_chunk_predictions()`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/scripts/droid_conditioned_i2av.py)

That points back to the generation path itself.

## Best Current Solution

If the goal is to make the rollout behaviorally correct, the best current solution is:

1. keep the corrected first cache window
2. keep `state_source=predicted`
3. use the official closed-loop semantics for cache/history updates
4. evaluate policy quality from action rollout first

I do **not** recommend using imagined video rollback as the primary pass/fail signal for policy correctness.

Why:

- action rollback dropped sharply after the fix
- video rollback did not
- this suggests imagined video still contains open-loop generation artifacts even when action rollout is more coherent

Concretely, the server code supports that conclusion:

- in [`wan_va_server.py`](/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/wan_va/wan_va_server.py), `_infer()` only uses `init_latent` when `frame_st_id == 0`
- for later chunks, the video branch starts from fresh noise and relies on cache only
- action rollout still benefits from corrected cache state, but video rollout has no fresh visual anchor after the first chunk

So the best current explanation is:

- the main temporal misalignment bug is fixed
- the remaining visual replay comes from open-loop chunk generation in video latent space, not from a simple seam/stitch bug

## Recommended Next Step

If we want to further reduce the remaining visual replay artifact, the next fix should target the video side specifically:

- compare chunk boundaries against rendered or teacher-forced observation windows
- or evaluate the policy through simulator/environment rollout instead of stitched imagined video

In short:

- the main infer bug is fixed
- action behavior is measurably better
- remaining video replay is now likely a limitation of imagined-video rollout rather than the same cache-window bug

## Run Command

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

RUN_TAG=$(date +%Y%m%d-%H%M%S) \
SAVE_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_conditioned_i2av_full_32gpu_${RUN_TAG} \
PRETRAINED_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_arm_infer_root_from_step2000 \
SAMPLE_ROOT=/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm \
EPISODE_LIMIT=64 \
STATE_SOURCE=predicted \
sbatch script/sbatch_droid_conditioned_i2av_full_32gpu.sh
```
