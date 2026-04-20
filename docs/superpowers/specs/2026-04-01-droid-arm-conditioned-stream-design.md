# DROID Arm-Conditioned Stream Design

## Goal

Extend the current DROID object-conditioned LingBot VA pipeline with a second clean visual condition stream for the robot arm, without changing the existing main video contract or mixing arm pixels into the object stream.

The desired end state is:

- main video stream: `cam_high + cam_wrist`
- object condition stream: `object_rgb_high`
- arm condition stream: `arm_rgb_high`
- action stream: 7D DROID action

The arm stream must not introduce:

- `arm_visibility`
- `arm_confidence`

and it must respect the same causal attention policy as the existing object stream.

## Current State

The current training dataset under [`droid_object_1k_lerobot_shards_v1`](/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1) contains:

- `observation.images.cam_high`
- `observation.images.cam_wrist`
- `observation.images.object_rgb_high`

and corresponding latents for those three video keys.

The current propose outputs already contain arm masks for the same episodes and same selected exterior view:

- `propose/outputs/.../masks/<source_episode_id>/<object_view>/arm/*.png`

The 676 training episodes can be aligned one-to-one to these arm mask directories by `(source_episode_id, object_view)`.

## Source View and Semantics

The object stream is currently built from the compare-selected exterior view, which is either:

- `exterior_1_left`
- `exterior_2_left`

That selected exterior view becomes `cam_high` for the episode.

The arm stream should use the exact same selected exterior view as the object stream. This preserves:

- camera alignment with `cam_high`
- temporal alignment with existing object masks
- compatibility with current latent extraction assumptions

The arm stream is therefore defined as:

`arm_rgb_high = cam_high masked by propose arm mask from the selected exterior view`

## Design Decision

Use a separate arm-conditioned stream instead of either:

1. merging arm into `object_rgb_high`
2. replacing object with an object-arm union stream

This keeps the manipulated target and the robot body semantically separate, which is important for:

- interpretability
- ablations
- attention control
- future extensions

## Dataset Design

Create a new dataset version derived from the existing 676-episode training set rather than rebuilding from raw `droid_tacc`.

Recommended new dataset root:

- `droid_object_1k_lerobot_shards_v2_arm`

This dataset keeps all existing content and adds:

- `images/observation.images.arm_rgb_high`
- `latents/.../observation.images.arm_rgb_high`

No new `arm_condition.jsonl` is required in the first version.

### Required Data Contract

Per episode, the arm stream must provide:

- arm RGB video aligned with `cam_high`
- arm latent file for each training segment
- `frame_ids` in the latent payload

It must not provide:

- visibility
- confidence

## Dataloader Design

The main video concat path remains unchanged:

- `cam_high`
- `cam_wrist`
- concatenate along latent width

This continues to produce the main latent tensor:

- shape equivalent to `48 x F x 12 x 40`

The object stream remains unchanged:

- separate latent tensor
- separate metadata

The new arm stream is added in parallel:

- separate latent tensor
- `frame_ids`

The dataloader output should become:

- `latents`
- `text_emb`
- `actions`
- `actions_mask`
- `object_dict`
- `arm_dict`

Where:

- `object_dict = {latents, visibility, confidence, frame_ids}`
- `arm_dict = {latents, frame_ids}`

## Model Design

### Sequence Structure

The current training sequence is:

1. noisy latent
2. clean latent
3. clean object
4. noisy action
5. clean action

The new sequence should be:

1. noisy latent
2. clean latent
3. clean object
4. clean arm
5. noisy action
6. clean action

### Concat Strategy

Do not spatially concatenate arm and object latents together.

Keep:

- main video concat: spatial concat along width
- object and arm concat: sequence concat at transformer input time

This preserves an explicit token-type boundary between object and arm.

### Arm Embedding

The arm stream should mirror the object stream structurally, but without visibility/confidence features.

Recommended approach:

- add an arm-specific visual embed path
- patchify arm latent tokens
- project them with an arm embedder

The arm tokens should use the same latent patch geometry and frame id scheme as object tokens.

### Text Input

Text remains unchanged:

- text continues to enter through the existing text embedding path
- text remains the only cross-attention input

Object and arm remain self-attention condition streams, not cross-attention streams.

## Causal Mask Policy

The arm stream must follow the same causal policy as the object stream.

Specifically:

- arm is a clean visual condition stream
- it must not expose future information
- it must not become a bypass around current causal masking

Operationally, the simplest correct policy is:

- treat arm tokens as the same condition class as object tokens in sequence metadata
- assign arm frame ids using the same chunk-to-frame mapping used for object
- allow noisy latent and noisy action tokens to attend to arm only where they would already be allowed to attend to object

No arm-specific relaxation of causal masking is allowed in v1.

## Infer Design

Training and infer must stay symmetric.

Infer should therefore gain a new optional arm path:

- raw input key: `arm_rgb_high`
- online encoding path: `_encode_arm_obs()`
- arm cache write path in `_compute_kv_cache()`

The infer-side order should become:

1. latent cache
2. object cache
3. arm cache
4. action cache

The arm stream should be optional at runtime, but the intended training/evaluation path is to provide it whenever object conditioning is provided.

## Experimental Scope

The first useful comparison set is:

1. object only
2. object + arm

Optional later ablations:

3. arm only
4. object-union-arm

The primary implementation target is only `object + arm`.

## Risks

Main risks are:

- breaking train/infer symmetry if arm is added only on the training side
- accidentally giving arm tokens looser causal access than object tokens
- silently mismatching frame ids between arm/object/main video streams
- overcomplicating the arm stream by inventing new metadata that the user does not want

The design avoids these risks by:

- reusing the same selected exterior view as object
- omitting arm visibility/confidence entirely
- keeping arm as a separate clean condition stream
- reusing the object causal policy

## Success Criteria

The design is correct when:

1. the new dataset version contains `arm_rgb_high` videos and latents for all 676 episodes
2. the dataloader returns `arm_dict` for every sample
3. the model accepts `arm_dict` without changing the main video concat contract
4. the causal mask treats arm like object, not like an unrestricted side channel
5. infer can optionally consume `arm_rgb_high` and write arm cache consistently with training
