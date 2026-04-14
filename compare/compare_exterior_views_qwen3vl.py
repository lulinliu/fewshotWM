#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
from datetime import datetime
from pathlib import Path
import sys

import av
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from propose.distributed_work import slice_work_items
    from propose.droid_tacc_dataset import (
        filter_episodes_by_exclusion_files,
        list_droid_tacc_episodes,
        load_episode_ids_from_files,
        normalize_episode_id,
    )
    from propose.qwen_output_parsing import (
        build_nonthinking_chat_template,
        extract_compare_choice_payload,
        should_retry_compare_choice,
    )
except ImportError:
    from propose.distributed_work import slice_work_items
    from propose.droid_tacc_dataset import (
        filter_episodes_by_exclusion_files,
        list_droid_tacc_episodes,
        load_episode_ids_from_files,
        normalize_episode_id,
    )
    from propose.qwen_output_parsing import (
        build_nonthinking_chat_template,
        extract_compare_choice_payload,
        should_retry_compare_choice,
    )


PROMPT = """You are comparing two synchronized exterior camera views of the same robot episode.

Choose the single better view if the goal is to obtain a video where the target object is clearer.

Judge using these criteria:
1. Which side shows the target object more clearly and with less blur.
2. Which side keeps the target object less occluded by the robot arm, gripper, or other objects.
3. Which side better reveals the robot-object interaction around the target object.
4. If the full scene looks fine but the target object is harder to see, do not prefer that side.

Important:
- Prioritize target-object visibility over overall scene aesthetics.
- Only choose LEFT, RIGHT, or TIE.
- Do not mention camera names or invent labels.
- Focus on the actual visuals, not on position alone.

Return valid JSON only, with this schema:
{"better_side":"left"|"right"|"tie","confidence":0.0,"reason":"short reason"}
"""

COMPARE_SYSTEM_PROMPT = (
    "You are a strict visual comparison annotator. "
    "Do not output chain-of-thought, reasoning, analysis, or <think> tags. "
    "Return only the final answer requested by the user prompt."
)

COMPARE_ANSWER_ONLY_PROMPT = """Return a single JSON object only.

Allowed schema:
{"better_side":"left"|"right"|"tie","confidence":0.0,"reason":"short reason"}

Rules:
- Do not output analysis.
- Do not output <think> tags.
- Do not output markdown fences.
- Keep reason under 12 words.
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare DROID exterior_1_left vs exterior_2_left with Qwen3-VL."
    )
    parser.add_argument(
        "--model-path",
        default=os.environ.get("QWEN3_VL_MODEL_PATH", str(REPO_ROOT / "qwen_cache")),
        help="Local path to Qwen3-VL checkpoint.",
    )
    parser.add_argument(
        "--droid-tacc-root",
        default=os.environ.get("DROID_TACC_ROOT", str(REPO_ROOT.parent / "droid_tacc")),
        help="Optional droid_tacc dataset root. When set, compare reads annotation/videos directly from this tree.",
    )
    parser.add_argument(
        "--exterior1-dir",
        default="/DATA/dayou/droid/videos/chunk-000/observation.images.exterior_1_left",
    )
    parser.add_argument(
        "--exterior2-dir",
        default="/DATA/dayou/droid/videos/chunk-000/observation.images.exterior_2_left",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Where results will be written. Default is compare/results/<timestamp>.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=20,
        help="How many paired episodes to evaluate.",
    )
    parser.add_argument(
        "--sample-mode",
        choices=["first", "random"],
        default="first",
        help="Pick the first N common episodes or a deterministic random subset.",
    )
    parser.add_argument(
        "--presentation-mode",
        choices=["alternate", "fixed", "random"],
        default="alternate",
        help="How to place the two cameras on the left/right side during comparison.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed used for sampling and random presentation order.",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=8,
        help="Frames sampled per video before building each contact sheet.",
    )
    parser.add_argument(
        "--thumb-width",
        type=int,
        default=192,
        help="Thumbnail width for each sampled frame.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--retry-max-new-tokens",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Enable trust_remote_code for processor/model loading if needed.",
    )
    parser.add_argument(
        "--exclude-episodes-file",
        dest="exclude_episodes_files",
        action="append",
        default=None,
        help="Text file listing episode ids or inclusive ranges like 5000-5999 to exclude before sampling.",
    )
    return parser.parse_args()


def ensure_output_dir(output_dir_arg: str) -> Path:
    if output_dir_arg:
        out_dir = Path(output_dir_arg)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(__file__).resolve().parent / "results" / f"chunk000_qwen3vl_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparisons").mkdir(parents=True, exist_ok=True)
    return out_dir


def collect_episode_names(dir1: Path, dir2: Path):
    names1 = {path.name for path in dir1.glob("*.mp4")}
    names2 = {path.name for path in dir2.glob("*.mp4")}
    common = sorted(names1 & names2)
    if not common:
        raise RuntimeError("No paired mp4 files found between the two exterior directories.")
    return common


def select_items(items, num_episodes: int, sample_mode: str, seed: int):
    if num_episodes <= 0:
        raise ValueError("--num-episodes must be > 0")
    if num_episodes > len(items):
        raise ValueError(
            f"Requested {num_episodes} episodes but only found {len(items)} paired videos."
        )
    if sample_mode == "first":
        return items[:num_episodes]
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(items)), num_episodes))
    return [items[index] for index in indices]


def sample_video_frames(video_path: Path, num_frames: int):
    if num_frames <= 0:
        raise ValueError("--num-frames must be > 0")
    with av.open(str(video_path)) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    if not frames:
        raise RuntimeError(f"No decodable frames found in {video_path}")
    indices = np.linspace(0, len(frames) - 1, num=min(num_frames, len(frames)), dtype=int)
    return [Image.fromarray(frames[idx]) for idx in indices.tolist()]


def build_contact_sheet(frames, title: str, thumb_width: int):
    font = ImageFont.load_default()
    thumb_height = max(1, round(frames[0].height * thumb_width / frames[0].width))
    cols = math.ceil(len(frames) / 2)
    rows = math.ceil(len(frames) / cols)
    padding = 12
    title_height = 28
    index_height = 18
    width = cols * thumb_width + (cols + 1) * padding
    height = title_height + rows * (thumb_height + index_height) + (rows + 1) * padding
    canvas = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    draw.text((padding, 6), title, fill=(10, 10, 10), font=font)
    for idx, frame in enumerate(frames):
        row = idx // cols
        col = idx % cols
        x = padding + col * (thumb_width + padding)
        y = title_height + padding + row * (thumb_height + index_height + padding)
        thumb = frame.resize((thumb_width, thumb_height), Image.Resampling.BICUBIC)
        canvas.paste(thumb, (x, y))
        draw.text((x, y + thumb_height + 2), f"t{idx}", fill=(30, 30, 30), font=font)
    return canvas


def build_comparison_image(left_frames, right_frames, episode_name: str, thumb_width: int):
    font = ImageFont.load_default()
    left_sheet = build_contact_sheet(left_frames, "LEFT VIEW", thumb_width)
    right_sheet = build_contact_sheet(right_frames, "RIGHT VIEW", thumb_width)
    gap = 24
    header_height = 48
    footer_height = 22
    width = left_sheet.width + right_sheet.width + gap * 3
    height = max(left_sheet.height, right_sheet.height) + header_height + footer_height + gap
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (gap, 10),
        f"{episode_name}: choose the side where the target object is clearer",
        fill=(0, 0, 0),
        font=font,
    )
    draw.text(
        (gap, 28),
        "Criteria: target-object clarity, target-object occlusion, and robot-object interaction.",
        fill=(50, 50, 50),
        font=font,
    )
    y = header_height
    canvas.paste(left_sheet, (gap, y))
    canvas.paste(right_sheet, (left_sheet.width + gap * 2, y))
    draw.text(
        (gap, height - footer_height),
        "Return only left, right, or tie in JSON.",
        fill=(70, 70, 70),
        font=font,
    )
    return canvas


def extract_json(raw_text: str):
    return extract_compare_choice_payload(raw_text)


def move_inputs_to_device(inputs, device):
    for key, value in list(inputs.items()):
        if hasattr(value, "to"):
            inputs[key] = value.to(device)
    return inputs


def init_distributed_context() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            backend = "nccl"
        else:
            backend = "gloo"
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend=backend)
    elif torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return distributed, rank, local_rank, world_size


def distributed_barrier(distributed: bool) -> None:
    if distributed and torch.distributed.is_initialized():
        torch.distributed.barrier()


def cleanup_distributed(distributed: bool) -> None:
    if distributed and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def load_model_and_processor(model_path: str, trust_remote_code: bool, device_index: int | None):
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    kwargs = {
        "torch_dtype": dtype,
        "local_files_only": True,
        "trust_remote_code": trust_remote_code,
    }
    if torch.cuda.is_available() and device_index is not None:
        kwargs["device_map"] = {"": device_index}
    else:
        kwargs["device_map"] = "auto"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        **kwargs,
    )
    processor = AutoProcessor.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    if hasattr(processor, "chat_template"):
        processor.nonthinking_chat_template = build_nonthinking_chat_template(processor.chat_template)
    return model, processor


def build_compare_messages(comparison_image_path: Path, answer_only: bool = False) -> list[dict]:
    user_prompt = COMPARE_ANSWER_ONLY_PROMPT if answer_only else PROMPT
    return [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": COMPARE_SYSTEM_PROMPT},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(comparison_image_path)},
                {"type": "text", "text": user_prompt},
            ],
        }
    ]


def generate_compare_output(
    model,
    processor,
    comparison_image_path: Path,
    max_new_tokens: int,
    answer_only: bool = False,
) -> str:
    messages = build_compare_messages(comparison_image_path, answer_only=answer_only)
    inputs = processor.apply_chat_template(
        messages,
        chat_template=getattr(processor, "nonthinking_chat_template", None),
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    model_device = next(model.parameters()).device
    inputs = move_inputs_to_device(inputs, model_device)
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    prompt_length = inputs["input_ids"].shape[1]
    trimmed = generated_ids[:, prompt_length:]
    output_text = processor.batch_decode(
        trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return output_text


def infer_choice(model, processor, comparison_image_path: Path, max_new_tokens: int, retry_max_new_tokens: int):
    budgets = [max_new_tokens]
    if retry_max_new_tokens > max_new_tokens:
        budgets.append(retry_max_new_tokens)
        budgets.append(max(retry_max_new_tokens * 2, retry_max_new_tokens + 512))
    budgets = list(dict.fromkeys(budgets))

    last_error: ValueError | None = None
    output_text = ""
    parsed = None
    for attempt_index, budget in enumerate(budgets):
        output_text = generate_compare_output(model, processor, comparison_image_path, budget, answer_only=False)
        try:
            parsed = extract_json(output_text)
            break
        except ValueError as exc:
            last_error = exc
            should_retry = should_retry_compare_choice(output_text) and attempt_index < len(budgets) - 1
            if not should_retry:
                break

    if parsed is None:
        output_text = generate_compare_output(
            model,
            processor,
            comparison_image_path,
            retry_max_new_tokens,
            answer_only=True,
        )
        parsed = extract_json(output_text)

    return output_text, parsed


def choose_layout(index: int, presentation_mode: str, rng: random.Random):
    if presentation_mode == "fixed":
        return ("exterior_1_left", "exterior_2_left")
    if presentation_mode == "alternate":
        if index % 2 == 0:
            return ("exterior_1_left", "exterior_2_left")
        return ("exterior_2_left", "exterior_1_left")
    if rng.random() < 0.5:
        return ("exterior_1_left", "exterior_2_left")
    return ("exterior_2_left", "exterior_1_left")


def map_side_to_view(better_side: str, left_source: str, right_source: str):
    if better_side == "left":
        return left_source
    if better_side == "right":
        return right_source
    if better_side == "tie":
        return "tie"
    raise ValueError(f"Unexpected better_side: {better_side}")


def write_json(path: Path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def build_episode_records(args):
    exclusion_files = [Path(path) for path in (args.exclude_episodes_files or [])]
    droid_tacc_root = Path(args.droid_tacc_root) if args.droid_tacc_root else None
    if droid_tacc_root is not None and droid_tacc_root.exists():
        episodes = list_droid_tacc_episodes(droid_tacc_root)
        episodes = filter_episodes_by_exclusion_files(episodes, exclusion_files)
        selected = select_items(episodes, args.num_episodes, args.sample_mode, args.seed)
        summary = {"droid_tacc_root": str(droid_tacc_root)}
        if exclusion_files:
            summary["exclude_episodes_files"] = [str(path) for path in exclusion_files]
            summary["num_excluded_episodes"] = len(load_episode_ids_from_files(exclusion_files))
        return [
            {
                "episode": episode.episode_id,
                "episode_file": f"{episode.episode_id}.mp4",
                "exterior1_path": episode.exterior1_path,
                "exterior2_path": episode.exterior2_path,
            }
            for episode in selected
        ], summary

    dir1 = Path(args.exterior1_dir)
    dir2 = Path(args.exterior2_dir)
    common_names = collect_episode_names(dir1, dir2)
    if exclusion_files:
        excluded_episode_ids = load_episode_ids_from_files(exclusion_files)
        common_names = [
            name
            for name in common_names
            if normalize_episode_id(name) not in excluded_episode_ids
        ]
    selected_names = select_items(common_names, args.num_episodes, args.sample_mode, args.seed)
    summary = {"exterior1_dir": str(dir1), "exterior2_dir": str(dir2)}
    if exclusion_files:
        summary["exclude_episodes_files"] = [str(path) for path in exclusion_files]
        summary["num_excluded_episodes"] = len(load_episode_ids_from_files(exclusion_files))
    return [
        {
            "episode": Path(name).stem,
            "episode_file": name,
            "exterior1_path": dir1 / name,
            "exterior2_path": dir2 / name,
        }
        for name in selected_names
    ], summary


def main():
    args = parse_args()
    out_dir = ensure_output_dir(args.output_dir)
    distributed, rank, local_rank, world_size = init_distributed_context()
    rng = random.Random(args.seed + rank)

    episode_records, summary_inputs = build_episode_records(args)
    if rank == 0:
        (out_dir / "selected_episodes.txt").write_text(
            "\n".join(record["episode"] for record in episode_records) + "\n",
            encoding="utf-8",
        )
    local_records = slice_work_items(episode_records, rank, world_size)

    print(f"[rank {rank}/{world_size}] Loading model from {args.model_path}", flush=True)
    model, processor = load_model_and_processor(args.model_path, args.trust_remote_code, local_rank if torch.cuda.is_available() else None)
    print(f"[rank {rank}] Model loaded", flush=True)

    results = []
    for idx, record in enumerate(local_records):
        episode_name = record["episode_file"]
        global_idx = episode_records.index(record)
        print(f"[rank {rank}] [{idx + 1}/{len(local_records)}] {episode_name}", flush=True)
        path1 = Path(record["exterior1_path"])
        path2 = Path(record["exterior2_path"])
        frames1 = sample_video_frames(path1, args.num_frames)
        frames2 = sample_video_frames(path2, args.num_frames)
        left_source, right_source = choose_layout(global_idx, args.presentation_mode, rng)
        left_frames = frames1 if left_source == "exterior_1_left" else frames2
        right_frames = frames2 if right_source == "exterior_2_left" else frames1
        comparison = build_comparison_image(left_frames, right_frames, episode_name, args.thumb_width)
        comparison_path = out_dir / "comparisons" / f"{Path(episode_name).stem}_compare.jpg"
        comparison.save(comparison_path, quality=95)
        raw_output, parsed = infer_choice(
            model=model,
            processor=processor,
            comparison_image_path=comparison_path,
            max_new_tokens=args.max_new_tokens,
            retry_max_new_tokens=args.retry_max_new_tokens,
        )
        better_side = parsed.get("better_side")
        better_view = map_side_to_view(better_side, left_source, right_source)
        result = {
            "episode": record["episode"],
            "episode_file": record["episode_file"],
            "left_source": left_source,
            "right_source": right_source,
            "better_side": better_side,
            "better_view": better_view,
            "confidence": parsed.get("confidence"),
            "reason": parsed.get("reason"),
            "comparison_image": str(comparison_path),
            "raw_output": raw_output,
            "row_index": global_idx,
        }
        results.append(result)
        print(
            f"[rank {rank}] -> better_side={better_side} better_view={better_view} confidence={result['confidence']} reason={result['reason']}",
            flush=True,
        )

    gathered_results = [None] * world_size if distributed else [results]
    if distributed:
        torch.distributed.all_gather_object(gathered_results, results)
        distributed_barrier(distributed)

    if rank != 0:
        cleanup_distributed(distributed)
        return

    merged_results = []
    for shard in gathered_results:
        merged_results.extend(shard or [])
    merged_results.sort(key=lambda row: row.get("row_index", 0))

    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in merged_results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "episode",
                "episode_file",
                "left_source",
                "right_source",
                "better_side",
                "better_view",
                "confidence",
                "reason",
                "comparison_image",
                "raw_output",
            ],
        )
        writer.writeheader()
        for row in merged_results:
            row = {key: value for key, value in row.items() if key != "row_index"}
            writer.writerow(row)

    counts = {}
    side_counts = {}
    for row in merged_results:
        counts[row["better_view"]] = counts.get(row["better_view"], 0) + 1
        side_counts[row["better_side"]] = side_counts.get(row["better_side"], 0) + 1

    summary = {
        "model_path": args.model_path,
        "num_episodes": len(merged_results),
        "sample_mode": args.sample_mode,
        "presentation_mode": args.presentation_mode,
        "seed": args.seed,
        "selected_episodes": [record["episode"] for record in episode_records],
        "counts": counts,
        "side_counts": side_counts,
        "world_size": world_size,
    }
    summary.update(summary_inputs)
    write_json(out_dir / "summary.json", summary)
    print(f"Done. Results written to {out_dir}", flush=True)
    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
