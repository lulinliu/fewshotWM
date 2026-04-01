# DROID Object-Conditioned LingBot-VA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert DROID-TACC episodes with object masks into LingBot-VA post-training format and add a past-only `object_clean` condition stream that participates in causal self-attention and KV cache without any fallback path.

**Architecture:** Add a dedicated DROID-to-LeRobot conversion pipeline that remaps the compare-selected exterior view into `cam_high`, derives `object_rgb_high` from real masks, and stores mask-backed metadata for post-training. Extend the LingBot-VA dataset loader, transformer training path, causal mask construction, and server KV-cache path so `object_clean` becomes a fifth stream in the shared self-attention sequence while video/action remain the only predicted outputs.

**Tech Stack:** Python 3.10, PyTorch 2.9, diffusers/Wan VAE, LeRobot dataset format, pytest, Slurm/TACC-style GPU jobs.

---

## File Structure

- Create: `wan_va/scripts/convert_droid_tacc_to_lerobot.py`
  - Offline conversion utility for mask-backed DROID episodes to LingBot-style LeRobot format.
- Create: `wan_va/dataset/droid_object_utils.py`
  - Reusable helpers for resolving object mask directories, confidence/visibility computation, and action mapping.
- Create: `tests/test_droid_object_conversion.py`
  - Unit tests for episode selection, camera remapping, mask alignment, and action conversion.
- Modify: `wan_va/dataset/lerobot_latent_dataset.py`
  - Load `object_rgb_high` latents and metadata, expose object tensors to training.
- Create: `tests/test_lerobot_object_dataset.py`
  - Dataset loader tests for object latent loading and shape contracts.
- Modify: `wan_va/modules/model.py`
  - Add object embedding, metadata-driven 5-stream attention mask, object-aware train forward path, and object-aware cache sizing.
- Create: `tests/test_object_condition_model.py`
  - Shape and causality tests for object stream assembly and mask behavior.
- Modify: `wan_va/train.py`
  - Prepare object inputs, integrate object stream into train forward path, add object augmentation/config hooks.
- Modify: `wan_va/wan_va_server.py`
  - Parse object observations, encode object stream, update KV cache, and keep future object tokens absent.
- Create: `tests/test_object_condition_server.py`
  - Smoke tests for server input preparation and KV-cache accounting.
- Modify: `wan_va/configs/va_robotwin_cfg.py`
  - Add object-related runtime config defaults.
- Modify: `wan_va/configs/va_robotwin_train_cfg.py`
  - Add dataset conversion/object training config defaults.
- Create: `script/run_droid_object_posttrain_smoke.sh`
  - Minimal verification entrypoint for short multi-GPU smoke runs on the converted dataset.

### Task 1: Build the DROID-to-LeRobot Conversion Pipeline

**Files:**
- Create: `wan_va/scripts/convert_droid_tacc_to_lerobot.py`
- Create: `wan_va/dataset/droid_object_utils.py`
- Test: `tests/test_droid_object_conversion.py`

- [ ] **Step 1: Write the failing tests**

```python
def test_selects_only_mask_backed_episodes(tmp_path):
    ...

def test_maps_selected_exterior_to_cam_high_and_wrist_to_cam_wrist(tmp_path):
    ...

def test_builds_segmented_object_rgb_and_visibility_confidence(tmp_path):
    ...

def test_maps_single_arm_droid_actions_into_lingbot_30d_format(tmp_path):
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest tests/test_droid_object_conversion.py -v`
Expected: FAIL because conversion utilities and script do not exist yet.

- [ ] **Step 3: Write minimal implementation**

Implement:
- episode enumeration from `droid_tacc/annotation/{train,val}`
- target-view discovery from `propose/outputs/.../masks/<episode_id>/<view>/object`
- camera remapping:
  - `0.mp4 -> exterior_1_left`
  - `1.mp4 -> exterior_2_left`
  - `2.mp4 -> wrist`
- mask-backed episode filtering
- segmented RGB generation for `object_rgb_high`
- visibility/confidence computation
- 30-D action mapping for DROID single-arm data
- LeRobot-style metadata generation with one full-length `action_config`

- [ ] **Step 4: Run test to verify it passes**

Run: `/scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest tests/test_droid_object_conversion.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_droid_object_conversion.py wan_va/dataset/droid_object_utils.py wan_va/scripts/convert_droid_tacc_to_lerobot.py
git commit -m "feat: add droid object dataset conversion"
```

### Task 2: Extend the Post-Training Dataset Loader for Object Latents

**Files:**
- Modify: `wan_va/dataset/lerobot_latent_dataset.py`
- Test: `tests/test_lerobot_object_dataset.py`

- [ ] **Step 1: Write the failing tests**

```python
def test_dataset_returns_object_latents_visibility_and_confidence(tmp_path):
    ...

def test_dataset_drops_segments_missing_object_latents(tmp_path):
    ...

def test_object_latent_shape_matches_high_cam_layout(tmp_path):
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest tests/test_lerobot_object_dataset.py -v`
Expected: FAIL because the loader does not return any object stream fields yet.

- [ ] **Step 3: Write minimal implementation**

Implement:
- object latent path resolution under `latents/.../observation.images.object_rgb_high`
- object metadata loading:
  - `frame_ids`
  - `visibility`
  - `confidence`
  - latent shape fields
- object tensor packaging in `__getitem__`
- explicit rejection of samples with missing object latent artifacts

- [ ] **Step 4: Run test to verify it passes**

Run: `/scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest tests/test_lerobot_object_dataset.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_lerobot_object_dataset.py wan_va/dataset/lerobot_latent_dataset.py
git commit -m "feat: load object latents for posttraining"
```

### Task 3: Add the Object-Clean Stream to the Transformer and Attention Mask

**Files:**
- Modify: `wan_va/modules/model.py`
- Test: `tests/test_object_condition_model.py`

- [ ] **Step 1: Write the failing tests**

```python
def test_forward_train_accepts_five_stream_sequence():
    ...

def test_object_stream_produces_80_tokens_per_frame_for_high_cam():
    ...

def test_noisy_queries_cannot_read_same_frame_object_clean_tokens():
    ...

def test_object_stream_does_not_change_output_heads_shape():
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest tests/test_object_condition_model.py -v`
Expected: FAIL because the model only supports 4 streams and hardcoded latent/action masks.

- [ ] **Step 3: Write minimal implementation**

Implement:
- `object_patch_embedding_mlp`
- object token packing: `feature + visibility + confidence`
- metadata-driven `FlexAttnFunc.init_mask(...)`
- 5-stream unified train sequence:
  - `video_noisy`
  - `video_clean`
  - `object_clean`
  - `action_noisy`
  - `action_clean`
- object grid generation for compact `8x10` high-cam layout
- object-aware cache sizing
- preserve output heads for video/action only

- [ ] **Step 4: Run test to verify it passes**

Run: `/scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest tests/test_object_condition_model.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_object_condition_model.py wan_va/modules/model.py
git commit -m "feat: add causal object condition stream"
```

### Task 4: Integrate Object Inputs into Training and Server KV Cache

**Files:**
- Modify: `wan_va/train.py`
- Modify: `wan_va/wan_va_server.py`
- Modify: `wan_va/configs/va_robotwin_cfg.py`
- Modify: `wan_va/configs/va_robotwin_train_cfg.py`
- Test: `tests/test_object_condition_server.py`

- [ ] **Step 1: Write the failing tests**

```python
def test_train_input_dict_includes_object_stream_metadata():
    ...

def test_server_prepare_input_accepts_object_observation():
    ...

def test_compute_kv_cache_accounts_for_object_tokens():
    ...

def test_inference_does_not_invent_future_object_tokens():
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest tests/test_object_condition_server.py -v`
Expected: FAIL because training and server code do not accept object inputs yet.

- [ ] **Step 3: Write minimal implementation**

Implement:
- object stream preparation in training input dict
- object dropout/occlusion/confidence config knobs
- server observation parsing:
  - `object_rgb_high`
  - `object_visibility`
  - `object_confidence`
- object writes during `compute_kv_cache(obs)`
- explicit omission of future object token fabrication during rollout
- conservative object history update path keyed by confidence

- [ ] **Step 4: Run test to verify it passes**

Run: `/scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest tests/test_object_condition_server.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_object_condition_server.py wan_va/train.py wan_va/wan_va_server.py wan_va/configs/va_robotwin_cfg.py wan_va/configs/va_robotwin_train_cfg.py
git commit -m "feat: wire object condition through train and server"
```

### Task 5: Add Smoke Validation Entrypoints and Run End-to-End Checks

**Files:**
- Create: `script/run_droid_object_posttrain_smoke.sh`
- Modify: `README.md`

- [ ] **Step 1: Write the failing test**

```python
def test_smoke_script_builds_expected_train_command():
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest tests/test_droid_object_conversion.py tests/test_lerobot_object_dataset.py tests/test_object_condition_model.py tests/test_object_condition_server.py -v`
Expected: either FAIL because smoke entrypoint/docs are missing or PASS for unit tests before the smoke script is added.

- [ ] **Step 3: Write minimal implementation**

Implement:
- smoke script that:
  - points at the converted dataset
  - uses `/scratch/project/prj-02-phai-lab/lulin/post/bin/python`
  - runs a minimal train forward / short distributed smoke
- README notes for:
  - DROID conversion path
  - object-only episode subset
  - required object observation payloads
  - smoke validation commands

- [ ] **Step 4: Run test and smoke verification**

Run:
- `/scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest tests/test_droid_object_conversion.py tests/test_lerobot_object_dataset.py tests/test_object_condition_model.py tests/test_object_condition_server.py -v`
- `bash script/run_droid_object_posttrain_smoke.sh`

Expected:
- unit tests PASS
- smoke script reaches short train/inference validation without object-path errors

- [ ] **Step 5: Commit**

```bash
git add README.md script/run_droid_object_posttrain_smoke.sh tests/test_droid_object_conversion.py tests/test_lerobot_object_dataset.py tests/test_object_condition_model.py tests/test_object_condition_server.py
git commit -m "docs: add droid object condition validation flow"
```

## Execution Notes

- Use `/scratch/project/prj-02-phai-lab/lulin/post/bin/python` directly rather than shell activation.
- If `pytest` is missing in the environment, install it into `/scratch/project/prj-02-phai-lab/lulin/post` before starting Task 1 verification.
- Before long-running training claims, run fresh verification in this order:
  - unit tests
  - conversion smoke on a tiny episode subset
  - single-process train forward
  - server `compute_kv_cache` smoke
  - short 8-GPU node smoke run
- For the 8-GPU validation job, use a short-duration Slurm allocation and capture absolute command lines plus logs under `train_out/` or a dedicated smoke directory.
