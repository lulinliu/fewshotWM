# Droid Tacc Propose Adaptation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Adapt the propose-on-compare-view stage to consume `droid_tacc` episode metadata and include wrist frames during target proposal, without changing compare logic.

**Architecture:** Add a small stdlib-only metadata resolver for `droid_tacc`, cover it with focused unit tests, and integrate it into the propose pipeline as an optional data source. Keep SAM3 segmentation on the compare-selected exterior view, while expanding Qwen target proposal to see exterior 1, exterior 2, and wrist frames together.

**Tech Stack:** Python, unittest, existing Qwen3VL + SAM3 propose pipeline

---

### Task 1: Add droid_tacc metadata tests

**Files:**
- Create: `tests/__init__.py`
- Create: `tests/test_droid_tacc_dataset.py`

- [ ] Write a failing test for resolving instruction and three camera paths from a synthetic annotation file.
- [ ] Run `python -m unittest tests.test_droid_tacc_dataset` and confirm it fails before implementation.

### Task 2: Add reusable droid_tacc metadata helpers

**Files:**
- Create: `propose/__init__.py`
- Create: `propose/droid_tacc_dataset.py`

- [ ] Implement episode id normalization and compare-row resolution.
- [ ] Implement annotation parsing for instruction, exterior 1, exterior 2, and wrist paths.
- [ ] Re-run `python -m unittest tests.test_droid_tacc_dataset` and confirm it passes.

### Task 3: Integrate helper into propose pipeline

**Files:**
- Modify: `propose/vlm_sam3_target_object_on_compare_view.py`
- Modify: `propose/run_vlm_sam3_target_object_on_compare_view.sh`
- Modify: `propose/run_vlm_sam3_target_object_on_compare_view_ddp.sh`

- [ ] Add `droid_tacc`-aware path resolution that preserves the old path-based flow as fallback.
- [ ] Expand proposal prompt image construction to include wrist frames when available.
- [ ] Update default model paths to repo-local caches where appropriate.

### Task 4: Verify and document command shape

**Files:**
- Modify: `propose/README.md`

- [ ] Run focused verification for the metadata helper tests.
- [ ] Run a lightweight script sanity check on the updated propose entrypoint.
- [ ] Document the adapted command shape for this repo layout.
