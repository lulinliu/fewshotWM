# DROID Object Condition And 7D Action Implementation

## What I implemented

This branch adds two connected changes for the DROID pipeline:

1. Object-conditioned training and inference using a dedicated object visual stream.
2. Single-arm DROID action/state conversion to a 7D format: `pose(6) + gripper(1)`.

The goal was to make DROID data fit the LingBot-VA training stack without keeping the older wider action layouts, while also injecting object-only visual evidence into the model in a causal way.

## End-to-end implementation flow

### 1. Filter DROID episodes to only mask-backed samples

I first added utilities to only keep episodes that have valid object masks and a consistent exterior camera view.

- `wan_va/dataset/droid_object_utils.py`
  - `collect_mask_backed_episode_records(...)` scans DROID annotations plus SAM output folders and only keeps episodes with:
    - an annotation json
    - a valid mask folder
    - a complete set of mask frames
    - a resolved target camera view
  - the selected exterior camera is promoted to `cam_high`
  - wrist view stays mapped to `cam_wrist`

This keeps the converted dataset aligned with the object masks instead of assuming all episodes are usable.

### 2. Convert DROID episodes into LeRobot shards with object images

The dataset conversion path is implemented in:

- `wan_va/scripts/convert_droid_tacc_to_lerobot.py`

For each selected episode, the converter:

1. Loads the chosen exterior video and wrist video.
2. Loads the per-frame object masks.
3. Builds an object-only RGB image with `build_segmented_object_rgb(...)`.
4. Computes two scalar signals per frame:
   - `visibility`
   - `confidence`
5. Writes frames into the LeRobot dataset with:
   - `observation.images.cam_high`
   - `observation.images.cam_wrist`
   - `observation.images.object_rgb_high`
   - `action`
   - `observation.state`

It also writes episode-level object metadata into `meta/object_condition.jsonl`, containing:

- `episode_index`
- `source_episode_id`
- `object_view`
- `visibility`
- `confidence`

So after conversion, object conditioning exists in two forms:

- image stream: `observation.images.object_rgb_high`
- metadata stream: per-frame visibility/confidence

### 3. Convert DROID action/state into 7 dimensions

The 7D mapping lives in:

- `wan_va/dataset/droid_object_utils.py`

The key design choice is:

- keep only the first 6 Cartesian values
- append gripper as the 7th dimension
- ignore joint actions/states for DROID single-arm training

Implementation details:

- `_compose_pose_and_gripper(...)`
  - truncates or pads Cartesian input to 6 dims
  - concatenates gripper to produce shape `(T, 7)`
  - also returns a boolean mask marking valid channels
- `map_droid_single_arm_actions(...)`
  - intentionally discards `joints`
  - returns `pose(6) + gripper(1)`
- `map_droid_single_arm_state(...)`
  - uses the same rule for state construction

That means the converted DROID action/state contract is:

- `action = [x, y, z, rx, ry, rz, gripper]`
- `state = [x, y, z, rx, ry, rz, gripper]`

### 4. Make configs natively 7D

The DROID config is defined in:

- `wan_va/configs/va_droid_cfg.py`
- `wan_va/configs/va_droid_train_cfg.py`

Key changes:

- `action_dim = 7`
- `used_action_channel_ids = list(range(7))`
- quantile normalization stats are defined for exactly 7 channels
- object stream config is added:
  - `object_video_key = 'observation.images.object_rgb_high'`
  - object dropout / occlusion / confidence jitter knobs

This makes the model and dataloader agree on the new action width from config level instead of patching it later.

### 5. Attach object metadata to object latents

The object latents are post-processed by:

- `wan_va/scripts/attach_object_condition_to_latents.py`

This script reads `meta/object_condition.jsonl`, then walks all object latent files under:

- `latents/chunk-*/observation.images.object_rgb_high/episode_*.pth`

For each latent chunk, it injects:

- `visibility`
- `confidence`
- `start_frame`
- `end_frame`

using the latent chunk's frame ids.

This is important because the training dataset reads latents, not raw images. Without this step, the model would have object latents but no aligned per-frame quality signals.

### 6. Load object latents as a separate training stream

The dataset integration is in:

- `wan_va/dataset/lerobot_latent_dataset.py`

Main additions:

- `_build_object_condition_dict(...)`
  - reshapes object latent tensors into `C x F x H x W`
  - preserves:
    - `visibility`
    - `confidence`
    - `frame_ids`
- `__getitem__(...)`
  - loads regular latent chunk
  - loads object latent chunk
  - builds `out_dict["object_dict"]`

So each training sample now contains three logical inputs:

- latent video stream
- object latent stream
- action stream

### 7. Keep 7D training compatible with older wide action shards

There was one practical compatibility issue: some older shards may still contain wider action layouts.

To avoid breaking training, I added a compatibility path in:

- `wan_va/dataset/lerobot_latent_dataset.py`
  - `_action_post_process(...)`
- `wan_va/wan_va_server.py`
  - `preprocess_action(...)`

If `config.action_dim == 7` but the loaded action is wider:

- width `>= 29`: keep `action[:, :6]` and `action[:, 28:29]`
- width `>= 15`: keep `action[:, :6]` and `action[:, 14:15]`

So the fallback rule is always:

- keep the first 6 pose channels
- take the last gripper channel from the legacy layout

This lets us train and serve with `action_dim=7` even when some stored actions still come from older 15D or 29D conventions.

### 8. Add object condition into the transformer token stream

The model-side implementation is in:

- `wan_va/modules/model.py`

There are three important changes.

#### 8.1 Object-specific patch embedder

The model now has:

- `self.object_patch_embedding_mlp`

Unlike the normal latent patch embedder, this one takes:

- object latent patch features
- `visibility`
- `confidence`

That means each object token is not only visual but also quality-aware.

#### 8.2 Object tokens become a real stream in the sequence

In `forward_train(...)`, hidden states are concatenated in this order:

1. noisy latent tokens
2. clean latent condition tokens
3. object tokens
4. noisy action tokens
5. clean action condition tokens

So object conditioning is not a side input or late fusion trick. It is part of the causal sequence the transformer attends over.

#### 8.3 Sequence metadata expanded from 4 streams to 5 streams

`_build_sequence_metadata(...)` now builds sequence ids, frame ids, noise ids, and split sizes for:

- latent noisy
- latent clean
- object clean
- action noisy
- action clean

Object tokens are assigned their own frame ids, and cache allocation also accounts for them.

This is what makes object tokens participate correctly in causal attention and KV caching.

## How object condition works conceptually

The object condition path is:

1. DROID mask output identifies the object in the chosen exterior view.
2. Converter builds `object_rgb_high` by masking the original frame.
3. Converter computes `visibility` and `confidence`.
4. Object image latents are stored.
5. Visibility/confidence are attached to the same latent chunks.
6. Dataset returns `object_dict` with latents + metadata.
7. Model appends visibility/confidence onto object patch features.
8. Object tokens are inserted into the transformer sequence as past clean condition tokens.

So the model receives both:

- what the object looks like
- how reliable / visible that object observation is

## How the 7D action path works conceptually

The 7D action path is:

1. Read DROID Cartesian action.
2. Keep only the first 6 pose values.
3. Append gripper as channel 7.
4. Set `action_dim=7` in config.
5. Normalize with 7D quantile stats.
6. Train model heads with 7D action input/output.
7. Add fallback slicing for older wider actions at dataset and server time.

This keeps the DROID training target simple and stable.

## Training and inference wiring

### Training

- `wan_va/train.py`
  - loads transformer with `action_dim=config.action_dim`
  - dataset now returns `object_dict`
  - `_prepare_input_dict(...)` forwards:
    - `latent_dict`
    - `object_dict`
    - `action_dict`

### Inference / server

- `wan_va/wan_va_server.py`
  - keeps `action_dim=7` handling in preprocessing
  - accepts object observation latents plus:
    - `object_visibility`
    - `object_confidence`
  - includes object tokens in cache planning

So the same object-conditioned structure is available in both offline training and online rollout/inference.

## Validation I added

The main checks are covered by tests:

- `tests/test_droid_object_conversion.py`
  - mask-backed episode filtering
  - camera selection
  - segmented object RGB construction
  - visibility/confidence computation
  - DROID single-arm action mapping to 7D
- `tests/test_attach_object_condition_to_latents.py`
  - latent metadata injection
  - frame id alignment
- `tests/test_lerobot_object_dataset.py`
  - object latent loading
  - `object_dict` shape/content
  - 7D action post-processing
- `tests/test_object_condition_model.py`
  - object token embedding path
  - five-stream sequence metadata
  - causal masking behavior
- `tests/test_object_condition_server.py`
  - training input includes `object_dict`
  - nested object tensors move correctly
  - server accepts object observations
  - KV cache includes object tokens
  - server postprocess returns 7D actions

## Key files

- Conversion and utilities
  - `wan_va/dataset/droid_object_utils.py`
  - `wan_va/scripts/convert_droid_tacc_to_lerobot.py`
  - `wan_va/scripts/attach_object_condition_to_latents.py`
- Config
  - `wan_va/configs/va_droid_cfg.py`
  - `wan_va/configs/va_droid_train_cfg.py`
- Dataset
  - `wan_va/dataset/lerobot_latent_dataset.py`
- Model
  - `wan_va/modules/model.py`
- Train / server
  - `wan_va/train.py`
  - `wan_va/wan_va_server.py`
- Tests
  - `tests/test_droid_object_conversion.py`
  - `tests/test_attach_object_condition_to_latents.py`
  - `tests/test_lerobot_object_dataset.py`
  - `tests/test_object_condition_model.py`
  - `tests/test_object_condition_server.py`

## Short summary

The branch changes DROID from a generic wide-action robot dataset into a single-arm, object-conditioned setup tailored for LingBot-VA:

- actions/states are standardized to 7D
- object evidence becomes an explicit latent stream
- visibility/confidence are carried alongside object latents
- the transformer consumes object tokens causally, not as an afterthought
- old wide action shards are still tolerated through compatibility slicing
