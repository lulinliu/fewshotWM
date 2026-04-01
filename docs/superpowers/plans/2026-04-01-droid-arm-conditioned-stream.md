# Droid Arm-Conditioned Stream Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a separate arm-conditioned visual stream to the DROID object-conditioned LingBot VA pipeline using the already-generated propose arm masks for the existing 676-episode training set.

**Architecture:** Build a new dataset variant by augmenting the existing `droid_object_1k_lerobot_shards_v1` shards with `arm_rgb_high` videos and latents, then extend the dataloader, transformer sequence construction, and infer cache path so arm becomes a second clean visual condition stream alongside object. Keep arm minimal: latent tokens plus frame ids only, no arm visibility/confidence, and preserve current causal masking semantics by treating arm like object in sequence metadata.

**Tech Stack:** Python, PyTorch, current `wan_va` dataset/model/server stack, LeRobot shard layout, pytest, shell scripts

---

### Task 1: Specify the arm-augmented dataset contract and create generation tests

**Files:**
- Create: `tests/test_droid_arm_condition_dataset.py`
- Create: `wan_va/scripts/augment_lerobot_with_arm_stream.py`
- Test: `tests/test_droid_arm_condition_dataset.py`

- [ ] **Step 1: Write the failing dataset augmentation tests**

Add tests that assert:
- propose arm masks can be matched by `(source_episode_id, object_view)`
- arm RGB frames are generated from `cam_high` with the aligned arm mask
- the arm-augmented shard metadata includes `observation.images.arm_rgb_high`

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest -q tests/test_droid_arm_condition_dataset.py`
Expected: FAIL because the augmentation script does not exist yet

- [ ] **Step 3: Implement the augmentation script**

Implement a script that:
- reads existing shard metadata and `object_condition.jsonl`
- locates propose `arm/*.png` directories by `(source_episode_id, object_view)`
- generates `images/observation.images.arm_rgb_high`
- updates shard `meta/info.json` to include the new video feature

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest -q tests/test_droid_arm_condition_dataset.py`
Expected: PASS

### Task 2: Extend latent extraction to support the new arm video key

**Files:**
- Modify: `wan_va/scripts/extract_lerobot_latents.py`
- Modify: `wan_va/configs/va_droid_cfg.py`
- Test: `tests/test_droid_arm_condition_dataset.py`

- [ ] **Step 1: Write/update failing tests for arm latent extraction wiring**

Add assertions that:
- `arm_video_key` exists in config
- extraction logic can discover and encode `observation.images.arm_rgb_high`
- generated latent payload contains `latent` and `frame_ids` for arm

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest -q tests/test_droid_arm_condition_dataset.py`
Expected: FAIL on missing config/extraction support

- [ ] **Step 3: Implement minimal extraction support**

Implement:
- `va_droid_cfg.arm_video_key = 'observation.images.arm_rgb_high'`
- extraction support for the arm video key
- arm latent output path mirroring the object latent path

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest -q tests/test_droid_arm_condition_dataset.py`
Expected: PASS

### Task 3: Extend the dataloader with `arm_dict`

**Files:**
- Modify: `wan_va/dataset/lerobot_latent_dataset.py`
- Create: `tests/test_droid_arm_condition_loader.py`
- Test: `tests/test_droid_arm_condition_loader.py`

- [ ] **Step 1: Write the failing loader tests**

Add tests that assert:
- `_check_meta()` requires the arm latent file
- `__getitem__()` returns `arm_dict`
- `arm_dict` only contains `latents` and `frame_ids`
- main video latent concat remains unchanged

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest -q tests/test_droid_arm_condition_loader.py`
Expected: FAIL because the loader does not yet expose `arm_dict`

- [ ] **Step 3: Implement minimal loader changes**

Implement:
- `arm_video_key` support
- `_get_range_arm_latent_data()`
- `_build_arm_condition_dict()`
- `out_dict['arm_dict'] = ...`

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest -q tests/test_droid_arm_condition_loader.py`
Expected: PASS

### Task 4: Add arm tokens to the training sequence and preserve causal masking

**Files:**
- Modify: `wan_va/modules/model.py`
- Create: `tests/test_droid_arm_condition_model.py`
- Test: `tests/test_droid_arm_condition_model.py`

- [ ] **Step 1: Write the failing model tests**

Add tests that assert:
- training input accepts `arm_dict`
- sequence ordering becomes `latent, cond_latent, object, arm, noisy_action, cond_action`
- arm frame ids are built from `arm_dict.frame_ids`
- arm tokens are treated as clean visual condition tokens in sequence metadata
- split sizes and token counts include arm

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest -q tests/test_droid_arm_condition_model.py`
Expected: FAIL because model sequence metadata does not know about arm

- [ ] **Step 3: Implement minimal model changes**

Implement:
- arm embedding path
- arm grid-id construction
- arm-aware sequence metadata
- arm hidden-state concat in `forward_train()`

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest -q tests/test_droid_arm_condition_model.py`
Expected: PASS

### Task 5: Extend infer to encode and cache arm stream symmetrically

**Files:**
- Modify: `wan_va/wan_va_server.py`
- Create: `tests/test_droid_arm_condition_server.py`
- Test: `tests/test_droid_arm_condition_server.py`

- [ ] **Step 1: Write the failing server tests**

Add tests that assert:
- `_encode_arm_obs()` encodes `arm_rgb_high`
- `_prepare_latent_input()` can build `arm_res_lst`
- `_compute_kv_cache()` writes caches in order `latent -> object -> arm -> action`
- arm does not require visibility/confidence inputs

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest -q tests/test_droid_arm_condition_server.py`
Expected: FAIL because infer does not yet support arm

- [ ] **Step 3: Implement minimal infer changes**

Implement:
- `_encode_arm_obs()`
- `arm_res_lst` handling in `_prepare_latent_input()`
- arm token cache sizing in `_reset()`
- arm cache write in `_compute_kv_cache()`

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest -q tests/test_droid_arm_condition_server.py`
Expected: PASS

### Task 6: Build the arm-augmented dataset variant and run a smoke train

**Files:**
- Use: `wan_va/scripts/augment_lerobot_with_arm_stream.py`
- Use: `wan_va/scripts/extract_lerobot_latents.py`
- Use: `script/run_va_posttrain.sh`
- Output: `droid_object_1k_lerobot_shards_v2_arm`

- [ ] **Step 1: Generate the arm-augmented shard dataset**

Run the augmentation script to create:
- `images/observation.images.arm_rgb_high`
- updated `meta/info.json`

- [ ] **Step 2: Extract arm latents**

Run latent extraction so the new dataset variant contains:
- `latents/.../observation.images.arm_rgb_high`

- [ ] **Step 3: Run a 1-node smoke train**

Run a short DROID training smoke test against the new dataset variant and verify:
- dataset init succeeds
- `arm_dict` is consumed
- no causal-mask shape errors occur

- [ ] **Step 4: Verify expected artifacts**

Check:
- dataset root contains arm images and latents
- smoke training log reaches at least the first step

### Task 7: Run controlled ablations

**Files:**
- Use: arm-augmented dataset/config
- Output: training and infer logs under `train_out/`

- [ ] **Step 1: Run object-only baseline with unchanged code path**

Record:
- loss curves
- any infer-side metrics already used in current workflow

- [ ] **Step 2: Run object+arm version**

Record the same outputs and compare against baseline.

- [ ] **Step 3: Summarize whether arm helps**

Report:
- training stability
- infer qualitative differences
- any regression due to the extra clean stream
