# DROID Conditioned I2AV Full-Run 8GPU Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a safe 1-node/8-GPU full-run path for the 64-sample conditioned i2av job so each GPU processes a disjoint subset and the run writes one merged result directory.

**Architecture:** Keep the existing conditioned i2av runner single-process and add deterministic episode sharding via CLI flags. Then add a Slurm wrapper that launches eight independent workers, one per GPU, and merges worker outputs into a single top-level summary.

**Tech Stack:** Python, pytest, Slurm, bash

---

### Task 1: Add deterministic job sharding

**Files:**
- Modify: `wan_va/scripts/droid_conditioned_i2av.py`
- Modify: `tests/test_droid_conditioned_i2av.py`

- [ ] Write a failing test for deterministic, non-overlapping worker sharding.
- [ ] Run the targeted pytest command and verify import/behavior fails for the missing helper.
- [ ] Implement the minimal `shard_episode_jobs()` helper.
- [ ] Re-run the targeted test and verify it passes.

### Task 2: Wire worker sharding into the runner CLI

**Files:**
- Modify: `wan_va/scripts/run_droid_conditioned_i2av.py`

- [ ] Add `--worker-index` and `--num-workers` arguments.
- [ ] Apply episode limit first, then shard deterministically.
- [ ] Keep output format unchanged except for adding worker metadata to `summary.json`.

### Task 3: Add the Slurm full-run wrapper

**Files:**
- Create: `script/sbatch_droid_conditioned_i2av_full_8gpu.sh`

- [ ] Launch 8 background workers with `CUDA_VISIBLE_DEVICES=0..7`.
- [ ] Give each worker a disjoint shard index and a dedicated worker output directory.
- [ ] Merge worker `results.jsonl`, `results.csv`, and `summary.json` into one top-level run summary after all workers succeed.
- [ ] Fail fast if any worker exits non-zero.

### Task 4: Verify

**Files:**
- Test: `tests/test_droid_conditioned_i2av.py`
- Test: `script/sbatch_droid_conditioned_i2av_full_8gpu.sh`

- [ ] Run targeted pytest for conditioned i2av tests.
- [ ] Run `bash -n` on the new Slurm script.
- [ ] Report the script path and the `sbatch` command.
