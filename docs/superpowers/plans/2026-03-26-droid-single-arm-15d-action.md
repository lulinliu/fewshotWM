# DROID Single-Arm 15D Action Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert the DROID-specific LingBot-VA pipeline from a 30D dual-arm action interface to a single-arm 15D action interface covering `EEF(7) + joints(7) + gripper(1)` end to end.

**Architecture:** Keep the object-conditioned video pathway unchanged, but make the DROID action pathway consistently single-arm. DROID conversion utilities, dataset post-processing, DROID config, model action heads, train loss tensors, and server preprocess/postprocess must all agree on the same 15D action contract. The DROID-specific action heads are allowed to reinitialize against the base checkpoint because the architecture changes intentionally.

**Tech Stack:** Python 3.10, PyTorch 2.9, pytest, Slurm, LeRobot-format datasets, Wan/LingBot-VA training code.

---

## File Structure

- Modify: `wan_va/dataset/droid_object_utils.py`
  - Change DROID action mapping from LingBot 30D dual-arm layout to native single-arm 15D layout.
- Modify: `wan_va/configs/va_droid_cfg.py`
  - Set the DROID action contract to 15D and replace the old 30D remap metadata.
- Modify: `wan_va/dataset/lerobot_latent_dataset.py`
  - Remove DROID 30D remap assumptions in action post-processing and normalize the direct 15D action tensor.
- Modify: `wan_va/modules/model.py`
  - Make DROID action embedding/projection dimensions follow `action_dim=15`.
- Modify: `wan_va/wan_va_server.py`
  - Keep preprocess/postprocess and runtime masks consistent with the 15D action contract.
- Modify: `wan_va/train.py`
  - Preserve train-time shape handling after the action contract shrinks to 15D.
- Modify: `tests/test_droid_object_conversion.py`
  - Assert conversion emits 15D actions in `EEF+joints+gripper` order.
- Modify: `tests/test_lerobot_object_dataset.py`
  - Assert dataset post-processing outputs 15D tensors and no longer depends on the 30D padded layout.
- Modify: `tests/test_object_condition_server.py`
  - Assert server preprocessing/postprocessing uses 15D actions.

### Task 1: Lock in the 15D DROID Action Contract with Failing Tests

**Files:**
- Modify: `tests/test_droid_object_conversion.py`
- Modify: `tests/test_lerobot_object_dataset.py`
- Modify: `tests/test_object_condition_server.py`

- [ ] **Step 1: Write the failing tests**

```python
def test_maps_single_arm_droid_actions_into_15d_format():
    ...

def test_action_post_process_outputs_15d_actions_for_droid():
    ...

def test_server_postprocess_returns_15d_actions():
    ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run:
`PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition /scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest tests/test_droid_object_conversion.py tests/test_lerobot_object_dataset.py tests/test_object_condition_server.py -v`

Expected: FAIL because the DROID path still assumes 30D action tensors or 30D-derived runtime metadata.

### Task 2: Convert DROID Data and Configs to 15D

**Files:**
- Modify: `wan_va/dataset/droid_object_utils.py`
- Modify: `wan_va/configs/va_droid_cfg.py`

- [ ] **Step 1: Implement the minimal 15D conversion**

Implement:
- DROID action order as `EEF(7) + joints(7) + gripper(1)`
- `action_dim=15`
- `used_action_channel_ids=list(range(15))`
- 15D quantile stats only
- remove DROID-only dependence on the old 30D remap layout

- [ ] **Step 2: Re-run the focused tests**

Run:
`PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition /scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest tests/test_droid_object_conversion.py tests/test_lerobot_object_dataset.py tests/test_object_condition_server.py -v`

Expected: dataset/conversion/server tests pass for the new 15D action contract.

### Task 3: Propagate 15D Through Dataset, Model, Train, and Server

**Files:**
- Modify: `wan_va/dataset/lerobot_latent_dataset.py`
- Modify: `wan_va/modules/model.py`
- Modify: `wan_va/train.py`
- Modify: `wan_va/wan_va_server.py`

- [ ] **Step 1: Update runtime tensor handling**

Implement:
- dataset action post-processing without 30D padded remap assumptions
- model action input/output heads using `action_dim=15`
- train-time reshape/loss paths using the new action width
- server preprocess/postprocess and action masks for 15D only

- [ ] **Step 2: Run focused Python tests**

Run:
`PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition /scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest tests/test_lerobot_object_dataset.py tests/test_object_condition_server.py tests/test_train_cli.py -v`

Expected: PASS with no 30D DROID assumptions left in the action path.

### Task 4: Run Real-Data Sanity Checks and GPU Smoke Validation

**Files:**
- Modify: none unless validation reveals a real bug

- [ ] **Step 1: Run real-data action sanity checks**

Run a repo-local Python probe against:
`/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1`

Check:
- sample action shape is `(15, F, 4, 1)`
- value range is sane
- zero-pred action loss stays in a small `O(1-10)` range

- [ ] **Step 2: Run single-node train smoke**

Run:
`srun -p short --nodes=1 --gres=gpu:H200:1 ... --num-steps 1`

Expected:
- first-step `action_loss` is no longer in the `1e10` range
- no action-shape mismatch in model forward/loss

- [ ] **Step 3: Run 4-node distributed smoke**

Run:
`srun -p short --nodes=4 --ntasks=4 --ntasks-per-node=1 --gres=gpu:H200:8 ... --num-steps 1`

Expected:
- distributed DROID 15D training starts successfully
- no FSDP or attention-shape mismatch
- rank-0 log reports sane `action_loss`

