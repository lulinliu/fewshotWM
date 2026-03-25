# Exterior View Comparison with Qwen3-VL

This folder compares the paired DROID videos:

- `/DATA/dayou/droid/videos/chunk-000/observation.images.exterior_1_left`
- `/DATA/dayou/droid/videos/chunk-000/observation.images.exterior_2_left`

The script samples frames from each peer video, builds a side-by-side comparison image, and asks the local `Qwen3-VL-8B-Instruct` checkpoint to choose the side where the target object is clearer, less occluded, and easier to follow during robot-object interaction.

To reduce presentation bias, the script can alternate or randomize which real camera is shown on the left or right side. The model answers only `left`, `right`, or `tie`, and the script maps that back to `exterior_1_left` or `exterior_2_left`.

## Default run

```bash
bash /DATA2/lulin2/oneshotWM/lingbot-va/compare/run_qwen3vl_exterior_compare.sh
```

Defaults:

- model: `/DATA2/lulin2/hf_cache/Qwen3-VL-8B-Instruct`
- episodes: first 20 paired videos in `chunk-000`
- presentation mode: `alternate`
- GPU: `CUDA_VISIBLE_DEVICES=4`

## Main outputs

The script writes a timestamped directory under:

`/DATA2/lulin2/oneshotWM/lingbot-va/compare/results/`

Key files:

- `selected_episodes.txt`: evaluated episode files
- `comparisons/*.jpg`: side-by-side frame sheets sent to the model
- `results.jsonl`: full structured results with left/right mapping and raw model output
- `results.csv`: compact table
- `summary.json`: aggregate counts

## Common options

```bash
/home/zhiwenfan/.conda/envs/vsibench/bin/python   /DATA2/lulin2/oneshotWM/lingbot-va/compare/compare_exterior_views_qwen3vl.py   --num-episodes 20   --sample-mode first   --presentation-mode alternate   --num-frames 8
```
