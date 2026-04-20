# Droid Conditioned I2AV Sample64 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a droid object-conditioned image-to-video-action generation path that saves both generated video and action outputs, then run it on the infer-ready sample64 dataset.

**Architecture:** Reuse the already-working droid object-conditioned inference primitives in `VA_Server` (`_reset`, `_infer`, `_compute_kv_cache`, `decode_one_video`) instead of adapting the base robotwin path. Add a dedicated offline sample runner that loads sample64 episodes, feeds `cam_high/cam_wrist/object_rgb_high/visibility/confidence`, saves `mp4 + action`, and keeps the implementation testable with small helper functions.

**Tech Stack:** Python, PyTorch, diffusers Wan VAE, existing `wan_va` server/config stack, pytest, av/imageio video IO

---

### Task 1: Add test coverage for conditioned offline I2AV episode generation

**Files:**
- Create: `tests/test_droid_conditioned_i2av.py`
- Test: `tests/test_droid_conditioned_i2av.py`

- [ ] **Step 1: Write the failing tests**

```python
def test_run_conditioned_episode_saves_video_and_actions(tmp_path):
    ...

def test_slice_object_metadata_matches_kv_window():
    ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest -q tests/test_droid_conditioned_i2av.py`
Expected: FAIL because the helper module does not exist yet

- [ ] **Step 3: Write minimal implementation helpers**

Create helpers that:
- read episode videos and metadata
- build first-frame obs and KV obs
- run conditioned generation with `_infer/_compute_kv_cache`
- save `mp4` plus `action1/action3`

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest -q tests/test_droid_conditioned_i2av.py`
Expected: PASS

### Task 2: Add droid conditioned I2AV config and CLI runner

**Files:**
- Create: `wan_va/configs/va_droid_i2va.py`
- Modify: `wan_va/configs/__init__.py`
- Create: `wan_va/scripts/run_droid_conditioned_i2av.py`

- [ ] **Step 1: Write/update failing tests for config/runner glue**

Add assertions that:
- `droid_i2av` is registered in `VA_CONFIGS`
- runner can build its output plan from sample64 metadata

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest -q tests/test_droid_conditioned_i2av.py`
Expected: FAIL on missing config mapping / runner behavior

- [ ] **Step 3: Implement minimal config and runner**

Implement:
- `va_droid_i2va.py` based on `va_droid_cfg`
- `infer_mode='i2va'`
- sample-root / episode-limit / fps defaults
- CLI runner that instantiates `VA_Server`, iterates episodes, and saves results

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest -q tests/test_droid_conditioned_i2av.py`
Expected: PASS

### Task 3: Real sample64 generation run

**Files:**
- Use: `wan_va/scripts/run_droid_conditioned_i2av.py`
- Output: `train_out/droid_conditioned_i2av_sample64_*`

- [ ] **Step 1: Run the conditioned I2AV runner on one GPU**

Run:

```bash
PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH \
PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition \
/scratch/project/prj-02-phai-lab/lulin/post/bin/python \
  wan_va/scripts/run_droid_conditioned_i2av.py \
  --config-name droid_i2av \
  --pretrained-root /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_infer_root_from_step3000 \
  --sample-root /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330 \
  --save-root /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_conditioned_i2av_sample64_<timestamp>
```

- [ ] **Step 2: Verify outputs**

Check for:
- `summary.json`
- `results.csv`
- per-episode `demo.mp4`
- per-episode `action1.npy` / `action3.npy`

- [ ] **Step 3: Summarize result paths and any failures**

Report:
- success count
- output root
- any episodes that failed and why
