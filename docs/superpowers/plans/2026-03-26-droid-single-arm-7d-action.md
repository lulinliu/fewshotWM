# DROID Single-Arm 7D Action Implementation Plan

> Supersedes the earlier 15D draft for DROID action handling.

## Goal

Convert the DROID-specific LingBot-VA path to a native 7D single-arm action interface:

- `eef pose/orientation (6)`
- `gripper (1)`

## Scope

- Update DROID conversion utilities to emit 7D tensors
- Update DROID config and normalization stats to 7D
- Remove DROID-only padded remap logic from dataset/server paths
- Keep model/runtime action shapes consistent with `action_dim=7`
- Rework focused tests to assert the 7D contract

## Steps

- [ ] Replace stale 15D expectations in:
  - `tests/test_droid_object_conversion.py`
  - `tests/test_lerobot_object_dataset.py`
  - `tests/test_object_condition_server.py`
- [ ] Run focused pytest to confirm RED on the new 7D contract
- [ ] Implement 7D action/state mapping in `wan_va/dataset/droid_object_utils.py`
- [ ] Set DROID config to `action_dim=7`, identity channel ids, and 7D quantile stats
- [ ] Remove DROID-specific pad/remap assumptions from `wan_va/dataset/lerobot_latent_dataset.py`
- [ ] Update server preprocess/postprocess and runtime masks to operate directly on 7D actions
- [ ] Run focused pytest until conversion/dataset/server tests pass
- [ ] Run a real-data sample sanity check against the DROID LeRobot shards
- [ ] Run the requested short-partition GPU smoke, ending with the 4-node, 8-GPU-per-node debug run

## Validation Targets

- DROID sample action shape is `(7, F, 4, 1)` after dataset post-process
- Server post-process returns `(7, F, H)` for DROID actions
- No code path depends on DROID joint-position channels
- No DROID path appends an extra padded action column
