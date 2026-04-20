# DROID Single-Arm 7D Action Design

## Goal

Replace the DROID-specific 30D and stale 15D action assumptions with a direct 7D contract that matches the source annotations:

- `cartesian_position`: 6D end-effector pose/orientation
- `gripper_position`: 1D gripper

Final DROID action/state contract:

`[eef_pose_6d, gripper_1d] -> 7D`

## Source-of-Truth Rules

1. DROID actions for this pipeline are single-arm only.
2. Joint positions are not part of the action stream.
3. The DROID action tensor is already in model/runtime order and should not be remapped through a LingBot dual-arm layout.
4. Missing-channel padding and inverse remap logic are no longer needed for DROID.

## Required End-to-End Shape

- Config `action_dim = 7`
- Config `used_action_channel_ids = [0, 1, 2, 3, 4, 5, 6]`
- Dataset normalized action tensor shape: `(7, latent_frame_num, action_per_frame, 1)`
- Server runtime action tensor shape: `(B, 7, F, action_per_frame, 1)`
- Model action heads follow `action_dim = 7`

## Data Mapping

For DROID conversion utilities:

- Take the first 6 values from `action.cartesian_position`
- Take 1 value from `action.gripper_position`
- Concatenate them into a 7D action

For state conversion utilities:

- Take the first 6 values from `observation.state.cartesian_position`
- Take 1 value from `observation.state.gripper_position`
- Concatenate them into a 7D state

If the cartesian tensor has more than 6 values, truncate to 6.
If it has fewer than 6 values, zero-pad only up to 6.

## Normalization

DROID quantile statistics must be 7D only.
No extra zero padding columns should be appended during preprocessing or postprocessing.

## Compatibility Notes

- Object-conditioned video latents stay unchanged.
- DROID action heads may load with mismatched pretrained shapes; that is expected because the action width changes intentionally.
- Any 15D/30D-specific tests should be replaced by 7D assertions.
