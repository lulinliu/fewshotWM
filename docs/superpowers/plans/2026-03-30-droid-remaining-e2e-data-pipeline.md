# DROID Remaining Data E2E Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a single Slurm entrypoint that processes all raw DROID-TACC episodes except the existing `5000-5999` subset into a fresh object-conditioned latent dataset with the same schema as the current 1k training shards.

**Architecture:** Extend the compare stage so it can exclude a configured episode set, then chain distributed `compare -> propose -> convert -> extract -> attach -> verify` in one batch script. Keep the data path identical to the current 1k pipeline so the resulting shards match existing training input shape and metadata keys.

**Tech Stack:** Python, Slurm, bash, PyTorch distributed launch, existing `compare/`, `propose/`, and `wan_va/scripts/` utilities.

---

### Task 1: Add episode exclusion support to the compare stage

**Files:**
- Modify: `compare/compare_exterior_views_qwen3vl.py`
- Modify: `propose/droid_tacc_dataset.py`
- Test: `tests/test_droid_tacc_dataset.py`

- [ ] **Step 1: Write the failing test**

Add a test that verifies a text file containing single episode ids and ranges like `5000-5999` is parsed correctly and removes those episodes from a loaded DROID episode list.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest -q tests/test_droid_tacc_dataset.py`
Expected: FAIL because exclusion helpers do not exist yet.

- [ ] **Step 3: Write minimal implementation**

Add helper(s) that parse an exclusion file and filter episodes by normalized episode id. Wire `compare_exterior_views_qwen3vl.py` to accept `--exclude-episodes-file` and apply the filter before sampling.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest -q tests/test_droid_tacc_dataset.py`
Expected: PASS

### Task 2: Add the reusable exclusion manifest and end-to-end Slurm script

**Files:**
- Create: `propose/exclude_episode_ranges_1k.txt`
- Create: `script/sbatch_droid_remaining_e2e.sh`

- [ ] **Step 1: Write the script contract down in code comments and env defaults**

Document the required inputs and outputs so the script can be re-run safely into a new folder.

- [ ] **Step 2: Write the batch script**

Create a Slurm script that:
- runs distributed compare over raw `droid_tacc` excluding `5000-5999`
- runs distributed propose on the compare output
- runs 16-way shard conversion into a fresh LeRobot shard root
- runs 128-way latent extraction
- attaches object metadata
- verifies resulting schema against the existing 1k shards

- [ ] **Step 3: Verify shell syntax**

Run: `bash -n script/sbatch_droid_remaining_e2e.sh`
Expected: PASS with no output

### Task 3: Verify the pipeline entrypoints still work together

**Files:**
- Test: `tests/test_droid_tacc_dataset.py`
- Verify: `script/sbatch_droid_remaining_e2e.sh`

- [ ] **Step 1: Run focused python tests**

Run: `pytest -q tests/test_droid_tacc_dataset.py tests/test_compare_subset.py tests/test_distributed_work.py`
Expected: PASS

- [ ] **Step 2: Smoke-check the new Slurm script rendering**

Run: `bash -n script/sbatch_droid_remaining_e2e.sh`
Expected: PASS

- [ ] **Step 3: Summarize the submission command**

Document the single `sbatch` command and the key output folders so the user can launch the job directly.
