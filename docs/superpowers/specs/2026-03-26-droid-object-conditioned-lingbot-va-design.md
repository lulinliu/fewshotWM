# DROID Object-Conditioned LingBot-VA Design

**Date:** 2026-03-26

## Goal

Adapt `lulin/droid_tacc` into LingBot-VA post-training format using only episodes that have object masks under `lulin/fewshotWM/propose/outputs/.../masks/<episode_id>/<view>/object/`, then add an `object_clean` causal condition stream to LingBot-VA so object history is encoded into latents, attention masks, and KV cache without any fallback path.

## Confirmed Decisions

- Keep only episodes with object masks.
- Use the compare-selected exterior view as the logical `cam_high`.
- Keep the DROID wrist video as the second visual stream.
- Build `object_rgb_high` only from the real mask plus the selected exterior video.
- Do not add `object_noisy`.
- Do not add object reconstruction, object diffusion loss, or an object output head.
- Do not add any fallback path when object data is missing.

## Current Repo Constraints

- `wan_va/dataset/lerobot_latent_dataset.py` currently reads only video latents and action tensors.
- `wan_va/modules/model.py` hardcodes a 4-stream training sequence:
  - `video_noisy`
  - `video_clean`
  - `action_noisy`
  - `action_clean`
- `FlexAttnFunc.init_mask(...)` hardcodes stream layout from latent and action tensor shapes.
- `wan_va/wan_va_server.py` encodes visual observations into video latents, prepares action inputs, and manages transformer KV cache.
- DROID-TACC view mapping is already defined in `propose/droid_tacc_dataset.py`:
  - `0.mp4 -> exterior_1_left`
  - `1.mp4 -> exterior_2_left`
  - `2.mp4 -> wrist`

## Data Conversion Design

### Source Data

- Raw episodes: `/scratch/project/prj-02-phai-lab/lulin/droid_tacc`
- Object masks: `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/propose/outputs/.../masks/<episode_id>/<target_view>/object/frame_*.png`

### Episode Selection

- Enumerate all DROID-TACC train/val annotations.
- Resolve the selected exterior view by whichever mask directory exists for the episode.
- Drop episodes with:
  - no object mask directory
  - multiple conflicting target-view mask directories
  - unreadable or length-mismatched mask frames
  - missing selected exterior video
  - missing wrist video

### Converted Dataset Layout

Create a new LeRobot-style dataset root with:

```text
<dataset_root>/
  videos/
    chunk-000/
      observation.images.cam_high/
      observation.images.cam_wrist/
      observation.images.object_rgb_high/
  latents/
    chunk-000/
      observation.images.cam_high/
      observation.images.cam_wrist/
      observation.images.object_rgb_high/
  meta/
    episodes.jsonl
    info.json
```

### Camera Remapping

- `observation.images.cam_high`: selected exterior video (`exterior_1_left` or `exterior_2_left`)
- `observation.images.cam_wrist`: DROID wrist video (`2.mp4`)
- `observation.images.object_rgb_high`: segmented RGB built from the selected exterior video and object mask

This gives LingBot-VA a stable logical camera interface even though DROID switches between two exterior roles.

### Episode Metadata

Each converted episode will include:

- `tasks`: from DROID instruction text
- `length`: DROID `video_length`
- `action_config`: a single segment covering the full episode

Example:

```json
{
  "episode_index": 5000,
  "tasks": ["Move the black tape to the left of the measuring tape farthest from you"],
  "length": 51,
  "action_config": [
    {
      "start_frame": 0,
      "end_frame": 51,
      "action_text": "Move the black tape to the left of the measuring tape farthest from you"
    }
  ]
}
```

### Action Mapping

Map DROID actions into LingBot-VA's required 30-D action format:

- left arm EEF: 7
- right arm EEF: 7
- left arm joints: 7
- right arm joints: 7
- left gripper: 1
- right gripper: 1

For DROID single-arm data:

- fill the active arm slots from DROID cartesian/joint/gripper action fields
- keep unused arm slots at zero
- keep mask aligned with the populated dimensions only

This conversion is explicit and deterministic; no learned projection is introduced.

## Object Condition Data Semantics

### Object RGB

For each frame:

- load the selected exterior RGB frame
- load `frame_XXXX.png` object mask
- binarize mask
- compute segmented RGB = RGB * mask

The segmented RGB frames become `object_rgb_high`.

### Visibility

Per frame:

- `visibility = 1.0` if the mask contains any foreground pixels
- `visibility = 0.0` otherwise

Visibility is later broadcast to token level.

### Confidence

Per frame:

- compute object area fraction
- compute connected-component compactness from the largest foreground component
- combine them into a scalar confidence in `[0, 1]`

This is a simple v1 reliability score meant to distinguish clean detections from fragmented or near-empty masks.

### Temporal Alignment

- object frames are aligned 1:1 with the selected exterior video frames before latent extraction
- latent extraction uses the same sampled `frame_ids` for `cam_high` and `object_rgb_high`
- object tokens only exist for observed frames

## Latent Extraction Design

Run the Wan VAE encoder on:

- `cam_high`
- `cam_wrist`
- `object_rgb_high`

Latent file structure mirrors the current training format, including:

- `latent`
- `latent_num_frames`
- `latent_height`
- `latent_width`
- `video_num_frames`
- `video_height`
- `video_width`
- `text_emb`
- `text`
- `frame_ids`
- `start_frame`
- `end_frame`
- `fps`
- `ori_fps`

For object latents, the text embedding stays tied to the episode instruction text so the latent artifact matches the existing loader contract.

## Model Design

### Unified Sequence

Training sequence expands from 4 streams to 5:

1. `video_noisy`
2. `video_clean`
3. `object_clean`
4. `action_noisy`
5. `action_clean`

Object is condition-only:

- included in self-attention
- excluded from outputs
- excluded from diffusion targets

### Object Tokenization

Object input comes from the high-camera latent only.

Assuming Wan latent shape for the high view:

- object latent: `[B, 48, F, 16, 20]`
- patch size: `(1, 2, 2)`
- tokens per frame: `8 * 10 = 80`
- raw patch feature dim: `48 * 1 * 2 * 2 = 192`

Each object token input is:

- patch feature: 192
- visibility: 1
- confidence: 1

Total object token input dim:

- `194`

Add a dedicated object embedder:

- `object_patch_embedding_mlp: Linear(194, inner_dim)`

### Positional Encoding

Object uses a compact high-cam layout:

- frame axis aligned with high-cam frame ids
- height axis from `8`
- width axis from `10`

Object `grid_id` is generated independently and concatenated into the unified `full_grid_id`.

### Attention / Text Semantics

- object participates only in shared self-attention
- text remains cross-attention memory as-is
- object does not enter text cross-attention

## Causal Mask Design

Replace the current hardcoded mask builder with metadata-driven stream assembly.

Each stream contributes:

- `seq_ids`
- `frame_ids`
- `noise_ids`
- `grid_ids`

Noise ids:

- `video_noisy = 0`
- `video_clean = 1`
- `object_clean = 1`
- `action_noisy = 0`
- `action_clean = 1`

Rules:

- `clean -> clean`: can read current and past clean tokens
- `noisy -> clean`: can read strictly earlier clean tokens
- `noisy -> noisy`: keep the existing same-frame rule

This guarantees:

- future object tokens never leak
- same-frame `object_clean` is invisible to noisy targets
- past object history is readable by future legal queries

## KV Cache Design

### Inference Inputs

Add to observation payload:

- `obs['object_rgb_high']`
- `obs['object_visibility']`
- `obs['object_confidence']`

### Cache Write Policy

On reset or `compute_kv_cache(obs)`:

- encode observed `object_rgb_high`
- build `object_clean(t)`
- write object tokens to cache together with video and action history

During future generation:

- do not synthesize future object tokens

### Capacity

Cache capacity becomes:

- `video_token_per_chunk + object_token_per_chunk + action_token_per_chunk`

where:

- `object_token_per_chunk = frame_chunk_size * 80`

### Confidence-Aware History

No fallback branch is added, but cache update logic will avoid destructive overwrites:

- high confidence: normal write
- low confidence: preserve the token with low-confidence metadata and avoid replacing stronger historical object state in the auxiliary reliable-memory path
- middle confidence: soft merge into the reliable-memory path

This is implemented as conservative cache-side history management, not as a second model branch.

## Code Areas To Change

### Dataset / Conversion

- new DROID-to-LeRobot conversion script under `wan_va` or a sibling utility module
- `wan_va/dataset/lerobot_latent_dataset.py`
- config files for dataset root, camera keys, and object settings

### Model

- `wan_va/modules/model.py`

Required changes:

- object embedder
- 5-stream training assembly
- metadata-driven attention mask
- object grid handling
- object-aware cache sizing

### Training

- `wan_va/train.py`

Required changes:

- load object inputs from dataset
- prepare object latent/timestep metadata
- inject object stream into training forward pass
- add object augmentation knobs

### Inference

- `wan_va/wan_va_server.py`

Required changes:

- parse object inputs from observations
- encode object stream
- write object tokens during `compute_kv_cache`
- avoid future object fabrication during rollout

## Validation Plan

### Unit / Shape Validation

- converted dataset contains only mask-backed episodes
- `cam_high`, `cam_wrist`, and `object_rgb_high` frame counts align
- object latent shape matches `[B, 48, F, 16, 20]`
- object token shape matches `[B, 80F, inner_dim]`
- 5-way stream split reconstructs video/action outputs correctly

### Causality Validation

- changing future object frames does not affect earlier outputs
- noisy queries cannot read same-frame `object_clean`
- future object tokens are absent from cache and mask

### Cache Validation

- cache capacity includes object tokens
- repeated `compute_kv_cache` calls do not overflow
- later chunks reuse object history

### Regression Validation

- object stream zeroed out should keep behavior close to the current model
- loading older checkpoints should work with only object-related missing keys

### End-to-End Validation

- use environment: `/scratch/project/prj-02-phai-lab/lulin/post`
- install missing dependencies inside that environment
- run local smoke tests first
- request an 8-GPU node
- run short post-training and cache/inference validation loops
- fix failures iteratively until train and inference both complete successfully

## Risks

- DROID single-arm action mapping into LingBot's 30-D action format must be handled consistently across train and inference.
- Object mask coverage is a strict subset, so dataset conversion must produce stable split accounting.
- Existing training code assumes only video and action branches; adding object cleanly without disturbing outputs needs careful split bookkeeping.
- Existing cache implementation is slot-based and unaware of object semantics; conservative object-history updates must avoid corrupting attention memory.

## Out of Scope

- separated MoT architecture
- object generation
- object decoder or reconstruction loss
- multimodal fallback when object masks are absent
- keeping both DROID exterior views as simultaneous LingBot visual streams
