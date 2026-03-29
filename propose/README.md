# Qwen3VL + SAM3 Proposal

This folder contains a two-stage proposal pipeline for paired DROID exterior videos.

## Idea

1. Read `exterior_1_left` and `exterior_2_left` together with Qwen3-VL.
2. Ask Qwen3-VL to describe the manipulated `target object` as a short noun phrase.
3. Run SAM3 video segmentation on the compare-selected target view with multi-candidate text prompts.
4. If full-frame SAM3 is weak, use local Grounding DINO detection plus gripper-aware scoring to choose a target box, then rerun SAM3 inside the DINO-guided crop.
5. Remove robot-arm masks and keep the best detection-focused result.

For the local `droid_tacc` layout, the propose-on-compare-view script can now resolve instruction plus `exterior_1_left`, `exterior_2_left`, and `wrist_left` directly from `annotation/{train,val}/*.json`. Wrist frames are only used during target proposal; segmentation still runs on the compare-selected exterior view.

## Files

- `sync_sam3_cache.py`: populate `propose/sam_cache` from an existing local cache, or optionally download from the gated `facebook/sam3` repo.
- `vlm_sam3_target_object_pipeline.py`: end-to-end target-object proposal plus SAM3 mask pipeline.
- `sam_cache/`: local SAM3 checkpoint cache used by the pipeline.

## Design

- `DESIGN_dual_target_pipeline.md`: recommended next-step design for a dual-target proposal pipeline that separates semantic target naming from SAM3-friendly segmentation prompts.
- `representative_intrinsics.json`: cached role-wise median intrinsics used to project gripper priors for DINO box scoring.
- `dino_cache/`: local Grounding DINO checkpoint directory used by the DINO-to-SAM3 fallback.

## Notes

- `facebook/sam3` is gated on Hugging Face. If you already have access and a token, `sync_sam3_cache.py --download-if-missing` can download it.
- On this machine there is already a local SAM3 cache under `/DATA2/lulin2/sam3/hf_cache`, so the default behavior is to reuse that first.
- The detection score is heuristic: `detection_rate * mean_score * mean_area_frac^0.25`.
- The DINO fallback uses a local Grounding DINO detector for box localization and SAM3 for the final mask.
- Gripper projection is still approximate: it uses role-wise median exterior intrinsics plus per-episode parquet extrinsics and pose.
- This is a practical proposal script, not a benchmark-grade evaluation yet.

## Typical flow

```bash
python \
  /scratch/project/prj-02-phai-lab/lulin/fewshotWM/propose/make_compare_subset.py \
  --input-csv /path/to/compare/results.csv \
  --output-csv /scratch/project/prj-02-phai-lab/lulin/fewshotWM/compare/results/subset3000.csv \
  --num-episodes 3000

CUDA_VISIBLE_DEVICES=4 python \
  /scratch/project/prj-02-phai-lab/lulin/fewshotWM/propose/vlm_sam3_target_object_on_compare_view.py \
  --compare-results-csv /scratch/project/prj-02-phai-lab/lulin/fewshotWM/compare/results/subset3000.csv \
  --droid-tacc-root /scratch/project/prj-02-phai-lab/lulin/droid_tacc \
  --num-episodes 20 \
  --max-track-frames 96 \
  --output-dir /scratch/project/prj-02-phai-lab/lulin/fewshotWM/propose/outputs/compare_view_eval
```

For multi-node jobs, `run_vlm_sam3_target_object_on_compare_view_ddp.sh` now accepts `NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT`, and `NUM_PROCS`. Under Slurm, `SLURM_NNODES`, `SLURM_NODEID`, and `SLURM_JOB_NODELIST` are used automatically.

A ready-to-submit Slurm script is available at `propose/sbatch_vlm_sam3_target_object_on_compare_view_4nodes.sh`. By default it targets the local `medium` partition, requests `4` nodes with `8` H200 GPUs per node, creates a `3000`-episode compare subset, and then launches the distributed propose job.
