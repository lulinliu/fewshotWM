# DROID Object-Swap Counterfactual Sample64 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build two new sample64 datasets with internal object+text swaps (`near` and `far`), then run infer on them to measure how much the model depends on object condition.

**Architecture:** Reuse the existing arm-augmented sample64 dataset as the immutable base. Add a small manifest/pairing/clone pipeline that rewrites only object-conditioned assets and prompt text while preserving the original camera videos, arm stream, actions, and states. Then run the existing `run_droid_conditioned_i2av.py` infer path against the swapped sample roots.

**Tech Stack:** Python, JSONL/CSV, pathlib/shutil, existing sample64 LeRobot shard layout, existing conditioned i2av infer runner.

---

### File Map

**Create:**
- `wan_va/scripts/build_objectswap_sample64.py`
- `tests/test_build_objectswap_sample64.py`

**Modify:**
- `docs/superpowers/reports/2026-04-01-droid-object-only-cmds.md`
- `docs/superpowers/reports/2026-04-02-droid-objectswap-counterfactual-sample64.md`

**Outputs produced by the script:**
- `/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm_objectswap_near`
- `/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm_objectswap_far`

### Task 1: Add a Manifest Builder For Sample64

**Files:**
- Create: `wan_va/scripts/build_objectswap_sample64.py`
- Test: `tests/test_build_objectswap_sample64.py`

- [ ] **Step 1: Write the failing manifest test**

Create a test fixture with:
- one fake shard
- `episodes.jsonl`
- `object_condition.jsonl`
- mocked propose result rows

Assert the manifest rows contain:
- `shard`
- `episode_index`
- `source_episode_id`
- `length`
- `object_view`
- `task`
- `manipulated_target`
- `sam_target`

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_build_objectswap_sample64.py::test_build_manifest -v`
Expected: FAIL because the script does not exist yet.

- [ ] **Step 3: Write the minimal manifest implementation**

Implement helpers in `wan_va/scripts/build_objectswap_sample64.py` to:
- load sample64 shard metadata
- load propose result rows for the original 1k subset
- join by `source_episode_id`
- emit a deterministic manifest CSV

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_build_objectswap_sample64.py::test_build_manifest -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_build_objectswap_sample64.py wan_va/scripts/build_objectswap_sample64.py
git commit -m "feat: add sample64 objectswap manifest builder"
```

### Task 2: Add Internal Pairing Logic For `near` And `far` Swaps

**Files:**
- Modify: `wan_va/scripts/build_objectswap_sample64.py`
- Test: `tests/test_build_objectswap_sample64.py`

- [ ] **Step 1: Write the failing pairing tests**

Add tests that assert:
- donor never equals target
- pairing prefers same `object_view`
- `near` pairing avoids identical targets but keeps similar text/length
- `far` pairing maximizes target mismatch while still producing a full permutation

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_build_objectswap_sample64.py::test_build_near_pairs tests/test_build_objectswap_sample64.py::test_build_far_pairs -v`
Expected: FAIL

- [ ] **Step 3: Implement pairing helpers**

Add deterministic pairing functions that:
- compute a simple text similarity / distance score from `task`, `manipulated_target`, `sam_target`
- prefer same `object_view`
- produce a complete donor mapping for all 64 episodes
- write `swap_manifest.csv` and `swap_summary.json`

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_build_objectswap_sample64.py::test_build_near_pairs tests/test_build_objectswap_sample64.py::test_build_far_pairs -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_build_objectswap_sample64.py wan_va/scripts/build_objectswap_sample64.py
git commit -m "feat: add internal pairing logic for sample64 objectswaps"
```

### Task 3: Materialize Swapped Sample Roots

**Files:**
- Modify: `wan_va/scripts/build_objectswap_sample64.py`
- Test: `tests/test_build_objectswap_sample64.py`

- [ ] **Step 1: Write the failing materialization test**

Add a test that builds a tiny fake sample root and asserts the script:
- copies the full shard layout
- replaces only:
  - `videos/.../observation.images.object_rgb_high/...`
  - `latents/.../observation.images.object_rgb_high/...`
  - `meta/object_condition.jsonl`
  - `meta/episodes.jsonl` task text
- preserves:
  - `cam_high`
  - `cam_wrist`
  - `arm_rgb_high`
  - parquet actions/states

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_build_objectswap_sample64.py::test_materialize_swapped_root -v`
Expected: FAIL

- [ ] **Step 3: Implement swapped-root materialization**

Add script commands that:
- clone the base sample root into a new output root
- rewrite only the object assets / metadata / prompt text from donor episodes
- keep original episode indices and shard structure
- emit both `near` and `far` roots

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_build_objectswap_sample64.py::test_materialize_swapped_root -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_build_objectswap_sample64.py wan_va/scripts/build_objectswap_sample64.py
git commit -m "feat: materialize swapped sample64 roots"
```

### Task 4: Build Real `near` And `far` Datasets

**Files:**
- Use: `wan_va/scripts/build_objectswap_sample64.py`

- [ ] **Step 1: Run the real dataset builder**

Run:

```bash
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

export PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH
export PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition

python wan_va/scripts/build_objectswap_sample64.py \
  --sample-root /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm \
  --propose-root /scratch/project/prj-02-phai-lab/lulin/fewshotWM/propose/outputs/subset1000_short_16nodes_full_masks \
  --near-root /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm_objectswap_near \
  --far-root /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm_objectswap_far
```

- [ ] **Step 2: Verify root contents**

Check:
- both roots exist
- each has 64 episodes
- each has `swap_manifest.csv`
- each has rewritten `episodes.jsonl` and `object_condition.jsonl`

- [ ] **Step 3: Commit**

```bash
git add wan_va/scripts/build_objectswap_sample64.py tests/test_build_objectswap_sample64.py
git commit -m "feat: generate swapped sample64 datasets"
```

### Task 5: Smoke Infer On Swapped Data

**Files:**
- Use: `wan_va/scripts/run_droid_conditioned_i2av.py`

- [ ] **Step 1: Run a 1-GPU smoke infer on `near`**

Run:

```bash
srun --immediate=60 -p short --nodes=1 --ntasks=1 --gres=gpu:H200:1 --time=00:45:00 bash -lc '
set -euo pipefail
cd /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition
export PATH=/scratch/project/prj-02-phai-lab/lulin/post/bin:$PATH
export PYTHONPATH=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition
export TOKENIZERS_PARALLELISM=false

RUN_DIR=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_arm_i2av_objectswap_near_smoke_$(date +%Y%m%d-%H%M%S)

python wan_va/scripts/run_droid_conditioned_i2av.py \
  --config-name droid_arm_i2av \
  --pretrained-root /scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_1k_arm_infer_root_from_step3000 \
  --sample-root /scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm_objectswap_near \
  --episode-limit 4 \
  --save-root \"$RUN_DIR\"
'
```

- [ ] **Step 2: Verify smoke artifacts**

Check:
- `summary.json`
- `results.csv`
- `demo.mp4`
- `actions_all.npy`

- [ ] **Step 3: Repeat for `far`**

Run the same command with the `far` sample root and a new save root.

### Task 6: Run Full64 Infer And Write Report

**Files:**
- Modify: `docs/superpowers/reports/2026-04-02-droid-objectswap-counterfactual-sample64.md`

- [ ] **Step 1: Run full64 infer on `near`**

Use the existing 8-GPU sbatch path with `SAMPLE_ROOT=..._objectswap_near`.

- [ ] **Step 2: Run full64 infer on `far`**

Use the existing 8-GPU sbatch path with `SAMPLE_ROOT=..._objectswap_far`.

- [ ] **Step 3: Compare against original**

Report:
- action MAE
- circular rotation MAE
- rollback
- a few representative video triplets:
  - GT
  - original
  - swapped

- [ ] **Step 4: Save report**

Write findings to:
- `docs/superpowers/reports/2026-04-02-droid-objectswap-counterfactual-sample64.md`

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/reports/2026-04-02-droid-objectswap-counterfactual-sample64.md
git commit -m "docs: record sample64 objectswap counterfactual results"
```
