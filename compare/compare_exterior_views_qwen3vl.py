#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import random
import re
from datetime import datetime
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare DROID exterior_1_left vs exterior_2_left with Qwen3-VL."
    )
    parser.add_argument(
        "--model-path",
        default=os.environ.get("QWEN3_VL_MODEL_PATH", "/DATA2/lulin2/hf_cache/Qwen3-VL-8B-Instruct"),
        help="Local path to Qwen3-VL-8B-Instruct.",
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
        default=160,
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Enable trust_remote_code for processor/model loading if needed.",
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


def select_episode_names(common_names, num_episodes: int, sample_mode: str, seed: int):
    if num_episodes <= 0:
        raise ValueError("--num-episodes must be > 0")
    if num_episodes > len(common_names):
        raise ValueError(
            f"Requested {num_episodes} episodes but only found {len(common_names)} paired videos."
        )
    if sample_mode == "first":
        return common_names[:num_episodes]
    rng = random.Random(seed)
    return sorted(rng.sample(common_names, num_episodes))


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
    text = raw_text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    inline = re.search(r"(\{.*\})", text, flags=re.DOTALL)
    if inline:
        try:
            return json.loads(inline.group(1))
        except json.JSONDecodeError:
            pass

    lower = text.lower()
    if "left" in lower and "right" not in lower:
        return {"better_side": "left", "confidence": None, "reason": text}
    if "right" in lower and "left" not in lower:
        return {"better_side": "right", "confidence": None, "reason": text}
    if "tie" in lower:
        return {"better_side": "tie", "confidence": None, "reason": text}

    raise ValueError(f"Could not parse model output as JSON: {raw_text}")


def move_inputs_to_device(inputs, device):
    for key, value in list(inputs.items()):
        if hasattr(value, "to"):
            inputs[key] = value.to(device)
    return inputs


def load_model_and_processor(model_path: str, trust_remote_code: bool):
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto",
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    processor = AutoProcessor.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    return model, processor


def infer_choice(model, processor, comparison_image_path: Path, max_new_tokens: int):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(comparison_image_path)},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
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


def main():
    args = parse_args()
    out_dir = ensure_output_dir(args.output_dir)
    dir1 = Path(args.exterior1_dir)
    dir2 = Path(args.exterior2_dir)
    rng = random.Random(args.seed)

    common_names = collect_episode_names(dir1, dir2)
    selected_names = select_episode_names(common_names, args.num_episodes, args.sample_mode, args.seed)
    (out_dir / "selected_episodes.txt").write_text("\n".join(selected_names) + "\n")

    print(f"Loading model from {args.model_path}", flush=True)
    model, processor = load_model_and_processor(args.model_path, args.trust_remote_code)
    print("Model loaded", flush=True)

    results = []
    for idx, episode_name in enumerate(selected_names):
        print(f"[{idx + 1}/{len(selected_names)}] {episode_name}", flush=True)
        path1 = dir1 / episode_name
        path2 = dir2 / episode_name
        frames1 = sample_video_frames(path1, args.num_frames)
        frames2 = sample_video_frames(path2, args.num_frames)
        left_source, right_source = choose_layout(idx, args.presentation_mode, rng)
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
        )
        better_side = parsed.get("better_side")
        better_view = map_side_to_view(better_side, left_source, right_source)
        result = {
            "episode": Path(episode_name).stem,
            "episode_file": episode_name,
            "left_source": left_source,
            "right_source": right_source,
            "better_side": better_side,
            "better_view": better_view,
            "confidence": parsed.get("confidence"),
            "reason": parsed.get("reason"),
            "comparison_image": str(comparison_path),
            "raw_output": raw_output,
        }
        results.append(result)
        print(
            f"  -> better_side={better_side} better_view={better_view} confidence={result['confidence']} reason={result['reason']}",
            flush=True,
        )

    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in results:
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
        for row in results:
            writer.writerow(row)

    counts = {}
    side_counts = {}
    for row in results:
        counts[row["better_view"]] = counts.get(row["better_view"], 0) + 1
        side_counts[row["better_side"]] = side_counts.get(row["better_side"], 0) + 1

    summary = {
        "model_path": args.model_path,
        "exterior1_dir": str(dir1),
        "exterior2_dir": str(dir2),
        "num_episodes": len(selected_names),
        "sample_mode": args.sample_mode,
        "presentation_mode": args.presentation_mode,
        "seed": args.seed,
        "selected_episodes": selected_names,
        "counts": counts,
        "side_counts": side_counts,
    }
    write_json(out_dir / "summary.json", summary)
    print(f"Done. Results written to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
