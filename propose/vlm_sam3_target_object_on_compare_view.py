#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import statistics
from datetime import datetime
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation as R
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    Sam3VideoModel,
    Sam3VideoProcessor,
)
from transformers.video_utils import load_video

try:
    from propose.droid_tacc_dataset import resolve_episode_from_compare_row
    from propose.qwen_output_parsing import (
        build_nonthinking_chat_template,
        extract_json_like_payload,
        has_unclosed_thinking_block,
    )
except ImportError:
    from droid_tacc_dataset import resolve_episode_from_compare_row
    from qwen_output_parsing import build_nonthinking_chat_template, extract_json_like_payload, has_unclosed_thinking_block


REPO_ROOT = Path(__file__).resolve().parents[1]
PROPOSE_DIR = Path(__file__).resolve().parent


TARGET_PROPOSAL_PROMPT_TEMPLATE = """You are given synchronized frames from the following camera views of the same robot manipulation episode: {view_summary}.

Task instruction:
{instruction}

Your job is to identify:
1. the true manipulated target in the task
2. the best short text prompt for SAM3 video segmentation

Definitions:
- manipulated_target: the object or operated part that is truly being manipulated in the task
- sam_target: a short phrase that is most likely to produce a stable SAM3 mask for the manipulated target region

Rules:
- Use the instruction and all provided views together.
- manipulated_target should be semantically correct even if it is a part, deformable region, or operated component.
- sam_target may be broader than manipulated_target if that improves segmentation.
- Do not output unrelated but visually salient objects.
- Do not output robot, gripper, table, or background.
- Keep each target phrase short, ideally 1 to 4 words.
- The reason must be very short, at most 12 words.
- target_type must be one of: object, part, deformable, container, surface.

Return valid JSON only:
{{"manipulated_target":"...","sam_target":"...","target_type":"...","reason":"..."}}
"""

TARGET_PROPOSAL_SYSTEM_PROMPT = (
    "You are a strict robot-vision annotation assistant. "
    "Do not output chain-of-thought, reasoning, analysis, or <think> tags. "
    "Return only the final JSON answer requested by the user prompt."
)

TARGET_PROPOSAL_ANSWER_ONLY_PROMPT_SUFFIX = """

Return a single JSON object only.
Schema:
{"manipulated_target":"...","sam_target":"...","target_type":"object|part|deformable|container|surface","reason":"..."}
- Do not output analysis.
- Do not output <think> tags.
- Do not output markdown fences.
- Keep reason under 12 words.
"""


ARM_PROMPTS_DEFAULT = [
    "robot arm and gripper",
    "robot arm",
    "robot gripper",
]

ALLOWED_TARGET_TYPES = {"object", "part", "deformable", "container", "surface"}
SPECIAL_TAIL_BIGRAMS = {"plush toy", "rubber duck", "plastic container", "plastic bag", "letter tile"}
PART_SUFFIXES = {"handle", "corner", "edge", "tip", "surface"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Use compare better_view as target view, propose multi-candidate targets, then run SAM3 with arm removal and DINO-to-SAM3 fallback selection.")
    p.add_argument("--qwen-model-path", default=os.environ.get("QWEN3_VL_MODEL_PATH", str(REPO_ROOT / "qwen_cache")))
    p.add_argument("--sam3-model-path", default=str(REPO_ROOT / "ckpt"))
    p.add_argument("--dino-model-path", default=str(REPO_ROOT / "dino_cache"))
    p.add_argument("--compare-results-csv", default=str(REPO_ROOT / "compare/results/chunk000_first20_target_object/results.csv"))
    p.add_argument("--droid-tacc-root", default=str(REPO_ROOT.parent / "droid_tacc"))
    p.add_argument("--instruction-jsonl", default="/DATA/dayou/droid/meta/episode_instruction_exterior12.jsonl")
    p.add_argument("--exterior1-dir", default="/DATA/dayou/droid/videos/chunk-000/observation.images.exterior_1_left")
    p.add_argument("--exterior2-dir", default="/DATA/dayou/droid/videos/chunk-000/observation.images.exterior_2_left")
    p.add_argument("--parquet-dir", default="/DATA/dayou/droid/data/chunk-000")
    p.add_argument("--intrinsics-json", default=os.environ.get("LINGBOT_VA_INTRINSICS_JSON"))
    p.add_argument("--camera-serials-json", default=os.environ.get("LINGBOT_VA_CAMERA_SERIALS_JSON"))
    p.add_argument("--representative-intrinsics-cache", default=str(PROPOSE_DIR / "representative_intrinsics.json"))
    p.add_argument("--num-episodes", type=int, default=20)
    p.add_argument("--sample-mode", choices=["first", "random"], default="first")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--proposal-frames", type=int, default=4)
    p.add_argument("--proposal-thumb-width", type=int, default=192)
    p.add_argument("--proposal-max-new-tokens", type=int, default=512)
    p.add_argument("--proposal-retry-max-new-tokens", type=int, default=1024)
    p.add_argument("--max-track-frames", type=int, default=96)
    p.add_argument("--sam3-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--arm-prompts", default=",".join(ARM_PROMPTS_DEFAULT), help="Comma-separated arm-related prompts to union together.")
    p.add_argument("--arm-dilate-px", type=int, default=1)
    p.add_argument("--clean-min-keep-ratio", type=float, default=0.15)
    p.add_argument("--disable-dino-fallback", action="store_true", help="Disable DINO-to-SAM3 fallback.")
    p.add_argument("--roi-fallback-threshold", type=float, default=0.0, help="Legacy debug knob. DINO fallback now only runs when the best full-frame SAM3 result failed.")
    p.add_argument("--dino-box-threshold", type=float, default=0.25)
    p.add_argument("--dino-text-threshold", type=float, default=0.25)
    p.add_argument("--dino-anchor-frames", type=int, default=4)
    p.add_argument("--dino-crop-margin-ratio", type=float, default=0.15)
    p.add_argument("--save-all-candidate-assets", action="store_true", help="Save per-prompt candidate masks/previews for debugging. By default only final outputs are saved.")
    p.add_argument("--output-dir", default="")
    return p.parse_args()


def ensure_output_dir(output_dir_arg: str) -> Path:
    if output_dir_arg:
        out_dir = Path(output_dir_arg)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = PROPOSE_DIR / "outputs" / f"compare_view_multi_candidate_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "target_object_proposals").mkdir(parents=True, exist_ok=True)
    (out_dir / "mask_previews").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    return out_dir



def load_compare_rows(compare_csv: Path) -> list[dict]:
    with compare_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No rows in compare csv: {compare_csv}")
    return rows



def select_rows(rows: list[dict], num_episodes: int, sample_mode: str, seed: int) -> list[dict]:
    if num_episodes > len(rows):
        raise ValueError(f"Requested {num_episodes} episodes but compare csv only has {len(rows)} rows.")
    if sample_mode == "first":
        return rows[:num_episodes]
    rng = random.Random(seed)
    idxs = sorted(rng.sample(range(len(rows)), num_episodes))
    return [rows[i] for i in idxs]



def load_instruction_map(instruction_jsonl: Path) -> dict[str, str]:
    instruction_map: dict[str, str] = {}
    with instruction_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            instruction = (obj.get("instruction") or "").strip()
            for key in ("video_exterior_1_left", "video_exterior_2_left"):
                video_path = obj.get(key, "")
                if not video_path:
                    continue
                stem = Path(video_path).stem
                if stem and stem not in instruction_map:
                    instruction_map[stem] = instruction
    return instruction_map


def format_view_summary(view_titles: list[str]) -> str:
    if not view_titles:
        return "no views"
    if len(view_titles) == 1:
        return view_titles[0]
    if len(view_titles) == 2:
        return f"{view_titles[0]} and {view_titles[1]}"
    return ", ".join(view_titles[:-1]) + f", and {view_titles[-1]}"




def load_representative_intrinsics(cache_path: Path, intrinsics_json: Path | None, camera_serials_json: Path | None) -> dict:
    if cache_path.exists():
        return json.loads(cache_path.read_text())

    if intrinsics_json is None or camera_serials_json is None:
        raise FileNotFoundError(
            "Representative intrinsics cache is missing. Provide --intrinsics-json and --camera-serials-json, "
            "or set LINGBOT_VA_INTRINSICS_JSON and LINGBOT_VA_CAMERA_SERIALS_JSON."
        )

    intrinsics = json.loads(intrinsics_json.read_text())
    camera_serials = json.loads(camera_serials_json.read_text())
    role_values = {
        "exterior_1_left": [],
        "exterior_2_left": [],
        "wrist_left": [],
    }

    for episode_id, roles in camera_serials.items():
        episode_intrinsics = intrinsics.get(episode_id, {})
        for serial_key, role_name in (
            ("ext1_cam_serial", "exterior_1_left"),
            ("ext2_cam_serial", "exterior_2_left"),
            ("wrist_cam_serial", "wrist_left"),
        ):
            serial = roles.get(serial_key)
            if serial and serial in episode_intrinsics:
                role_values[role_name].append(episode_intrinsics[serial]["cameraMatrix"])

    result = {
        "source_resolution": [1280, 720],
        "roles": {},
    }
    for role_name, matrices in role_values.items():
        if not matrices:
            continue
        result["roles"][role_name] = [
            float(statistics.median(values)) for values in zip(*matrices)
        ]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def scale_camera_matrix(camera_matrix: list[float], src_size: tuple[int, int], dst_size: tuple[int, int]) -> np.ndarray:
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    sx = dst_w / max(1, src_w)
    sy = dst_h / max(1, src_h)
    fx, cx, fy, cy = camera_matrix
    return np.array([
        [fx * sx, 0.0, cx * sx],
        [0.0, fy * sy, cy * sy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)


def pose6d_to_hmat(pose6d) -> np.ndarray:
    pose = np.asarray(pose6d, dtype=np.float64)
    hmat = np.eye(4, dtype=np.float64)
    hmat[:3, :3] = R.from_euler("xyz", pose[3:6]).as_matrix()
    hmat[:3, 3] = pose[:3]
    return hmat


def map_video_indices_to_metadata_indices(video_indices: np.ndarray, video_count: int, metadata_count: int) -> np.ndarray:
    if metadata_count <= 1 or video_count <= 1:
        return np.zeros(len(video_indices), dtype=int)
    ratios = np.asarray(video_indices, dtype=np.float64) / float(video_count - 1)
    mapped = np.rint(ratios * float(metadata_count - 1)).astype(int)
    return np.clip(mapped, 0, metadata_count - 1)


def project_base_point_to_pixel(base_point_xyz, cam_pose6d, camera_matrix: np.ndarray) -> tuple[float, float] | None:
    cam_to_base = pose6d_to_hmat(cam_pose6d)
    base_to_cam = np.linalg.inv(cam_to_base)
    point_h = np.concatenate([np.asarray(base_point_xyz, dtype=np.float64), np.array([1.0], dtype=np.float64)])
    point_cam = base_to_cam @ point_h
    depth = float(point_cam[2])
    if depth <= 1e-6:
        return None
    pixel = camera_matrix @ point_cam[:3]
    return float(pixel[0] / depth), float(pixel[1] / depth)


def forward_fill_points(points: list[tuple[float, float] | None], default_xy: tuple[float, float]) -> list[tuple[float, float]]:
    if not points:
        return []
    filled = list(points)
    last_valid = None
    for i, point in enumerate(filled):
        if point is not None:
            last_valid = point
        elif last_valid is not None:
            filled[i] = last_valid
    next_valid = None
    for i in range(len(filled) - 1, -1, -1):
        point = filled[i]
        if point is not None:
            next_valid = point
        elif next_valid is not None:
            filled[i] = next_valid
    return [point if point is not None else default_xy for point in filled]


def compute_crop_boxes(points_xy: list[tuple[float, float]], frame_size: tuple[int, int], crop_size: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    frame_h, frame_w = frame_size
    crop_w, crop_h = crop_size
    crop_w = min(frame_w, crop_w)
    crop_h = min(frame_h, crop_h)
    boxes = []
    for x, y in points_xy:
        cx = int(round(np.clip(x, 0, frame_w - 1)))
        cy = int(round(np.clip(y, 0, frame_h - 1)))
        x0 = int(np.clip(cx - crop_w // 2, 0, max(0, frame_w - crop_w)))
        y0 = int(np.clip(cy - crop_h // 2, 0, max(0, frame_h - crop_h)))
        x1 = x0 + crop_w
        y1 = y0 + crop_h
        boxes.append((x0, y0, x1, y1))
    return boxes


def build_gripper_roi_prior(
    parquet_path: Path,
    target_view: str,
    video_indices: np.ndarray,
    video_count: int,
    frame_size: tuple[int, int],
    representative_intrinsics: dict,
    roi_crop_size_ratio: float,
    roi_crop_min_size: int,
    roi_gripper_expand_px: int,
) -> dict:
    view_column = f"camera_extrinsics.{target_view}"
    columns = [
        "observation.state.cartesian_position",
        "observation.state.gripper_position",
        view_column,
    ]
    table = pq.read_table(parquet_path, columns=columns)
    meta_indices = map_video_indices_to_metadata_indices(video_indices, video_count, table.num_rows)
    selected = table.take(pa.array(meta_indices.tolist(), type=pa.int64())).to_pylist()

    frame_h, frame_w = frame_size
    role_camera_matrix = representative_intrinsics.get("roles", {}).get(target_view)
    if role_camera_matrix is None:
        raise RuntimeError(f"No representative intrinsics found for {target_view}")
    source_resolution = tuple(representative_intrinsics.get("source_resolution", [1280, 720]))
    camera_matrix = scale_camera_matrix(role_camera_matrix, source_resolution, (frame_w, frame_h))

    raw_points = []
    gripper_openings = []
    for row in selected:
        cartesian = row.get("observation.state.cartesian_position") or []
        cam_pose = row.get(view_column) or []
        gripper_open = float(row.get("observation.state.gripper_position") or 0.0)
        gripper_openings.append(float(np.clip(gripper_open, 0.0, 1.0)))
        if len(cartesian) < 3 or len(cam_pose) < 6:
            raw_points.append(None)
            continue
        raw_points.append(project_base_point_to_pixel(cartesian[:3], cam_pose[:6], camera_matrix))

    valid_points = [point for point in raw_points if point is not None]
    valid_rate = len(valid_points) / max(1, len(raw_points))
    if not valid_points:
        raise RuntimeError(f"No valid projected gripper points for {parquet_path.name} {target_view}")

    filled_points = forward_fill_points(raw_points, default_xy=(frame_w / 2.0, frame_h / 2.0))
    base_crop_w = max(roi_crop_min_size, int(round(frame_w * roi_crop_size_ratio)))
    base_crop_h = max(int(round(roi_crop_min_size * frame_h / max(1, frame_w))), int(round(frame_h * roi_crop_size_ratio)))
    expand_px = int(round(max(gripper_openings, default=0.0) * roi_gripper_expand_px))
    crop_w = min(frame_w, base_crop_w + expand_px)
    crop_h = min(frame_h, base_crop_h + int(round(expand_px * frame_h / max(1, frame_w))))
    crop_boxes = compute_crop_boxes(filled_points, frame_size=(frame_h, frame_w), crop_size=(crop_w, crop_h))

    return {
        "projected_points": filled_points,
        "valid_rate": valid_rate,
        "meta_indices": meta_indices.tolist(),
        "camera_matrix": camera_matrix.tolist(),
        "crop_size": [crop_w, crop_h],
        "crop_boxes": crop_boxes,
        "intrinsics_mode": "representative_role_median",
    }


def crop_video_frames(video_frames: np.ndarray, crop_boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    return np.stack([
        np.asarray(video_frames[frame_idx])[y0:y1, x0:x1]
        for frame_idx, (x0, y0, x1, y1) in enumerate(crop_boxes)
    ], axis=0)


def crop_mask_dict(frame_masks: dict[int, np.ndarray], crop_boxes: list[tuple[int, int, int, int]]) -> dict[int, np.ndarray]:
    cropped = {}
    for frame_idx, (x0, y0, x1, y1) in enumerate(crop_boxes):
        full_mask = frame_masks.get(frame_idx)
        if full_mask is None:
            continue
        cropped[frame_idx] = full_mask[y0:y1, x0:x1].copy()
    return cropped


def uncrop_mask_dict(frame_masks: dict[int, np.ndarray], crop_boxes: list[tuple[int, int, int, int]], full_frame_shape: tuple[int, int]) -> dict[int, np.ndarray]:
    frame_h, frame_w = full_frame_shape
    restored = {}
    for frame_idx, crop_mask in frame_masks.items():
        x0, y0, x1, y1 = crop_boxes[frame_idx]
        full_mask = np.zeros((frame_h, frame_w), dtype=bool)
        full_mask[y0:y1, x0:x1] = crop_mask
        restored[frame_idx] = full_mask
    return restored


def save_roi_prior_preview(frame_np: np.ndarray, crop_box: tuple[int, int, int, int], point_xy: tuple[float, float], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(frame_np.astype(np.uint8))
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = crop_box
    px, py = point_xy
    draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(255, 200, 0), width=2)
    radius = 4
    draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=(255, 64, 64), outline=(255, 64, 64))
    image.save(out_path)




def format_dino_text_prompt(text: str) -> str:
    prompt = normalize_text(text).lower().rstrip(".")
    return f"{prompt}." if prompt else ""


def clip_box_xyxy(box_xyxy, frame_size: tuple[int, int]) -> list[float]:
    frame_h, frame_w = frame_size
    x0, y0, x1, y1 = [float(x) for x in box_xyxy]
    x0 = float(np.clip(x0, 0, frame_w - 1))
    y0 = float(np.clip(y0, 0, frame_h - 1))
    x1 = float(np.clip(x1, x0 + 1, frame_w))
    y1 = float(np.clip(y1, y0 + 1, frame_h))
    return [x0, y0, x1, y1]


def box_center_xy(box_xyxy) -> tuple[float, float]:
    x0, y0, x1, y1 = [float(x) for x in box_xyxy]
    return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)


def box_area_fraction(box_xyxy, frame_size: tuple[int, int]) -> float:
    frame_h, frame_w = frame_size
    x0, y0, x1, y1 = [float(x) for x in box_xyxy]
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return area / max(1.0, float(frame_h * frame_w))


def score_dino_box(box_xyxy, detector_score: float, gripper_point_xy: tuple[float, float] | None, frame_size: tuple[int, int]) -> dict:
    frame_h, frame_w = frame_size
    cx, cy = box_center_xy(box_xyxy)
    if gripper_point_xy is None:
        gripper_distance = float(np.hypot(cx - frame_w / 2.0, cy - frame_h / 2.0))
    else:
        gripper_distance = float(np.hypot(cx - gripper_point_xy[0], cy - gripper_point_xy[1]))
    proximity = max(0.0, 1.0 - gripper_distance / max(1.0, float(np.hypot(frame_w, frame_h))))
    area_frac = box_area_fraction(box_xyxy, frame_size)
    size_prior_small = min(1.0, area_frac / 0.01)
    size_prior_large = min(1.0, 0.35 / max(area_frac, 1e-6))
    size_prior = max(0.0, size_prior_small * size_prior_large)
    combined = float(detector_score) * (0.5 + 0.5 * proximity) * size_prior
    return {
        "gripper_distance": gripper_distance,
        "gripper_proximity": proximity,
        "area_fraction": area_frac,
        "size_prior": size_prior,
        "combined_score": combined,
    }


def detect_dino_boxes_for_prompt(image_pil: Image.Image, text_prompt: str, model, processor, device: str, box_threshold: float, text_threshold: float) -> list[dict]:
    formatted_prompt = format_dino_text_prompt(text_prompt)
    if not formatted_prompt:
        return []
    inputs = processor(images=image_pil, text=formatted_prompt, return_tensors="pt")
    inputs = move_inputs_to_device(inputs, device)
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(device=device, dtype=next(model.parameters()).dtype)
    with torch.inference_mode():
        outputs = model(**inputs)
    processed = processor.post_process_grounded_object_detection(
        outputs,
        input_ids=inputs.get("input_ids"),
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[(image_pil.height, image_pil.width)],
    )[0]
    boxes = as_python_list(processed.get("boxes"))
    scores = as_python_list(processed.get("scores"))
    text_labels = processed.get("text_labels") or [formatted_prompt] * len(scores)
    detections = []
    for box_xyxy, score, label_text in zip(boxes, scores, text_labels):
        detections.append({
            "box_xyxy": [float(x) for x in box_xyxy],
            "score": float(score),
            "label_text": normalize_text(str(label_text)),
            "query_text": formatted_prompt,
        })
    return detections


def select_anchor_frame_indices(num_frames: int, num_anchors: int) -> list[int]:
    if num_frames <= 0:
        return []
    return sorted(set(np.linspace(0, num_frames - 1, num=min(num_frames, num_anchors), dtype=int).tolist()))


def run_dino_on_anchor_frames(video_frames: np.ndarray, candidate_prompts: list[dict], gripper_points: list[tuple[float, float]] | None, anchor_indices: list[int], model, processor, device: str, box_threshold: float, text_threshold: float) -> tuple[list[dict], list[dict]]:
    frame_h, frame_w = video_frames.shape[1:3]
    frame_size = (frame_h, frame_w)
    selected_runs = []
    selected_detections = []

    for frame_idx in anchor_indices:
        image_pil = Image.fromarray(np.asarray(video_frames[frame_idx]).astype(np.uint8))
        gripper_point_xy = None
        if gripper_points is not None and frame_idx < len(gripper_points):
            gripper_point_xy = tuple(float(x) for x in gripper_points[frame_idx])

        detections = []
        for candidate in candidate_prompts:
            prompt_detections = detect_dino_boxes_for_prompt(
                image_pil,
                candidate["prompt"],
                model,
                processor,
                device,
                box_threshold,
                text_threshold,
            )
            for det in prompt_detections:
                det["prompt"] = candidate["prompt"]
                det["source"] = candidate["source"]
                det["slug"] = candidate["slug"]
                det["frame_idx"] = int(frame_idx)
                det["box_xyxy"] = clip_box_xyxy(det["box_xyxy"], frame_size)
                det.update(score_dino_box(det["box_xyxy"], det["score"], gripper_point_xy, frame_size))
                detections.append(det)

        best_detection = max(detections, key=lambda x: (x["combined_score"], x["score"]), default=None)
        selected_runs.append({
            "frame_idx": int(frame_idx),
            "gripper_point_xy": list(gripper_point_xy) if gripper_point_xy is not None else None,
            "num_detections": len(detections),
            "selected": None if best_detection is None else {
                "prompt": best_detection["prompt"],
                "source": best_detection["source"],
                "slug": best_detection["slug"],
                "label_text": best_detection["label_text"],
                "box_xyxy": best_detection["box_xyxy"],
                "score": best_detection["score"],
                "combined_score": best_detection["combined_score"],
                "gripper_distance": best_detection["gripper_distance"],
                "gripper_proximity": best_detection["gripper_proximity"],
                "area_fraction": best_detection["area_fraction"],
            },
        })
        if best_detection is not None:
            selected_detections.append(best_detection)

    return selected_runs, selected_detections


def merge_dino_boxes(selected_detections: list[dict], frame_size: tuple[int, int], margin_ratio: float) -> list[int] | None:
    if not selected_detections:
        return None
    frame_h, frame_w = frame_size
    x0 = min(det["box_xyxy"][0] for det in selected_detections)
    y0 = min(det["box_xyxy"][1] for det in selected_detections)
    x1 = max(det["box_xyxy"][2] for det in selected_detections)
    y1 = max(det["box_xyxy"][3] for det in selected_detections)
    width = max(1.0, x1 - x0)
    height = max(1.0, y1 - y0)
    margin_x = width * margin_ratio
    margin_y = height * margin_ratio
    merged = clip_box_xyxy([x0 - margin_x, y0 - margin_y, x1 + margin_x, y1 + margin_y], frame_size)
    return [int(round(v)) for v in merged]


def save_dino_preview(frame_np: np.ndarray, out_path: Path, gripper_point_xy: tuple[float, float] | None = None, selected_box_xyxy: list[float] | None = None, merged_box_xyxy: list[int] | None = None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(frame_np.astype(np.uint8))
    draw = ImageDraw.Draw(image)
    if merged_box_xyxy is not None:
        mx0, my0, mx1, my1 = merged_box_xyxy
        draw.rectangle((mx0, my0, mx1 - 1, my1 - 1), outline=(255, 200, 0), width=2)
    if selected_box_xyxy is not None:
        x0, y0, x1, y1 = selected_box_xyxy
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(255, 64, 64), width=3)
    if gripper_point_xy is not None:
        px, py = gripper_point_xy
        radius = 4
        draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=(64, 255, 64), outline=(64, 255, 64))
    image.save(out_path)

def sample_video_frames(video_path: Path, num_frames: int) -> list[Image.Image]:
    with av.open(str(video_path)) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    if not frames:
        raise RuntimeError(f"No decodable frames in {video_path}")
    idxs = np.linspace(0, len(frames) - 1, num=min(num_frames, len(frames)), dtype=int)
    return [Image.fromarray(frames[i]) for i in idxs.tolist()]



def build_contact_sheet(frames: list[Image.Image], title: str, thumb_width: int) -> Image.Image:
    font = ImageFont.load_default()
    thumb_height = max(1, round(frames[0].height * thumb_width / frames[0].width))
    cols = len(frames)
    padding = 12
    title_height = 28
    width = cols * thumb_width + (cols + 1) * padding
    height = thumb_height + title_height + 2 * padding
    canvas = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    draw.text((padding, 6), title, fill=(10, 10, 10), font=font)
    for idx, frame in enumerate(frames):
        x = padding + idx * (thumb_width + padding)
        y = title_height + padding
        thumb = frame.resize((thumb_width, thumb_height), Image.Resampling.BICUBIC)
        canvas.paste(thumb, (x, y))
    return canvas



def build_target_object_prompt_image(view_frames: list[tuple[str, list[Image.Image]]], episode_name: str, thumb_width: int) -> Image.Image:
    font = ImageFont.load_default()
    sheets = [build_contact_sheet(frames, title, thumb_width) for title, frames in view_frames if frames]
    if not sheets:
        raise ValueError("Expected at least one populated view for target proposal image")
    gap = 24
    header = 48
    width = max(sheet.width for sheet in sheets) + gap * 2
    height = header + sum(sheet.height for sheet in sheets) + gap * (len(sheets) + 1)
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 10), f"{episode_name}: identify the manipulated target", fill=(0, 0, 0), font=font)
    draw.text((gap, 28), "Use instruction and all views together. Output JSON only.", fill=(60, 60, 60), font=font)
    y = header
    for sheet in sheets:
        canvas.paste(sheet, (gap, y))
        y += sheet.height + gap
    return canvas



def extract_json(raw_text: str) -> dict:
    return extract_json_like_payload(raw_text)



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



def load_qwen(qwen_model_path: str, device_index: int | None):
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    kwargs = {
        "torch_dtype": dtype,
        "local_files_only": True,
    }
    if torch.cuda.is_available() and device_index is not None:
        kwargs["device_map"] = {"": device_index}
    else:
        kwargs["device_map"] = "auto"
    model = Qwen3VLForConditionalGeneration.from_pretrained(qwen_model_path, **kwargs)
    processor = AutoProcessor.from_pretrained(qwen_model_path, local_files_only=True)
    processor.nonthinking_chat_template = build_nonthinking_chat_template(processor.chat_template)
    return model, processor



def load_sam3(sam3_model_path: str, sam3_dtype: str, device_index: int | None):
    dtype = getattr(torch, sam3_dtype)
    device = f"cuda:{device_index}" if torch.cuda.is_available() and device_index is not None else "cpu"
    model = Sam3VideoModel.from_pretrained(sam3_model_path, local_files_only=True).to(device=device, dtype=dtype)
    processor = Sam3VideoProcessor.from_pretrained(sam3_model_path, local_files_only=True)
    return model, processor, device, dtype


def load_dino(dino_model_path: str, device_index: int | None):
    device = f"cuda:{device_index}" if torch.cuda.is_available() and device_index is not None else "cpu"
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        dino_model_path,
        local_files_only=True,
        torch_dtype=torch.float32,
    ).to(device=device, dtype=torch.float32)
    processor = AutoProcessor.from_pretrained(dino_model_path, local_files_only=True)
    model.eval()
    return model, processor, device


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())



def infer_target_type(manipulated_target: str, sam_target: str, instruction: str) -> str:
    context = " ".join([manipulated_target, sam_target, instruction]).lower()
    if any(x in context for x in ["corner", "edge", "tip", "duvet", "blanket", "cloth"]):
        return "deformable"
    if any(x in context for x in ["handle", "knob", "lever", "drawer handle", "button", "switch"]):
        return "part"
    if any(x in context for x in ["drawer", "container", "box", "bowl", "cup", "pot", "bag"]):
        return "container"
    if any(x in context for x in ["surface", "windowsill", "window sill", "table top", "table surface", "seat"]):
        return "surface"
    return "object"



def generate_target_proposal_text(model, processor, messages: list[dict], max_new_tokens: int) -> str:
    inputs = processor.apply_chat_template(
        messages,
        chat_template=processor.nonthinking_chat_template,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    model_device = next(model.parameters()).device
    inputs = move_inputs_to_device(inputs, model_device)
    generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    prompt_length = inputs["input_ids"].shape[1]
    trimmed = generated_ids[:, prompt_length:]
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def build_target_proposal_messages(
    prompt_image_path: Path,
    prompt_text: str,
    answer_only: bool = False,
) -> list[dict]:
    user_prompt = prompt_text + (TARGET_PROPOSAL_ANSWER_ONLY_PROMPT_SUFFIX if answer_only else "")
    return [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": TARGET_PROPOSAL_SYSTEM_PROMPT},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(prompt_image_path)},
                {"type": "text", "text": user_prompt},
            ],
        },
    ]



def propose_target_info(
    model,
    processor,
    prompt_image_path: Path,
    instruction: str,
    view_summary: str,
    proposal_max_new_tokens: int,
    proposal_retry_max_new_tokens: int,
) -> tuple[dict, str]:
    prompt_text = TARGET_PROPOSAL_PROMPT_TEMPLATE.format(
        instruction=instruction if instruction else "(instruction unavailable)",
        view_summary=view_summary,
    )
    messages = build_target_proposal_messages(prompt_image_path, prompt_text, answer_only=False)
    budgets = [proposal_max_new_tokens]
    if proposal_retry_max_new_tokens > proposal_max_new_tokens:
        budgets.append(proposal_retry_max_new_tokens)

    last_error: ValueError | None = None
    parsed = None
    output_text = ""
    for attempt_index, budget in enumerate(budgets):
        output_text = generate_target_proposal_text(model, processor, messages, budget)
        try:
            parsed = extract_json(output_text)
            break
        except ValueError as exc:
            last_error = exc
            should_retry = has_unclosed_thinking_block(output_text) and attempt_index < len(budgets) - 1
            if not should_retry:
                break

    if parsed is None:
        answer_only_messages = build_target_proposal_messages(prompt_image_path, prompt_text, answer_only=True)
        output_text = generate_target_proposal_text(model, processor, answer_only_messages, proposal_retry_max_new_tokens)
        parsed = extract_json(output_text)

    manipulated_target = normalize_text(parsed.get("manipulated_target", parsed.get("target_object", "")))
    sam_target = normalize_text(parsed.get("sam_target", manipulated_target))
    target_type = normalize_text(parsed.get("target_type", "")).lower()
    reason = normalize_text(parsed.get("reason", ""))

    if not manipulated_target:
        raise ValueError(f"Missing manipulated_target in model output: {output_text}")
    if not sam_target:
        sam_target = manipulated_target
    if target_type not in ALLOWED_TARGET_TYPES:
        target_type = infer_target_type(manipulated_target, sam_target, instruction)

    return {
        "manipulated_target": manipulated_target,
        "sam_target": sam_target,
        "target_type": target_type,
        "reason": reason,
    }, output_text



def normalize_masks(masks: torch.Tensor) -> torch.Tensor:
    if masks.ndim == 4:
        masks = masks.squeeze(1)
    return masks



def as_python_list(value):
    if value is None:
        return []
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)



def bool_mask_to_png(mask: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(out_path)



def overlay_mask(frame_np: np.ndarray, mask: np.ndarray, color=(255, 0, 0)) -> np.ndarray:
    overlay = frame_np.copy()
    if mask.any():
        overlay[mask] = (0.6 * overlay[mask] + 0.4 * np.array(color)).astype(np.uint8)
    return overlay



def save_mask_assets(frame_np: np.ndarray, mask: np.ndarray, mask_dir: Path, preview_dir: Path, frame_idx: int, color=(255, 0, 0)) -> None:
    mask_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    bool_mask_to_png(mask, mask_dir / f"frame_{frame_idx:04d}.png")
    Image.fromarray(overlay_mask(frame_np, mask, color=color)).save(preview_dir / f"frame_{frame_idx:04d}.png")


def save_selected_masks(
    mask_root: Path,
    arm_masks: dict[int, np.ndarray],
    object_masks: dict[int, np.ndarray],
    total_frames: int,
    frame_shape: tuple[int, int],
) -> None:
    for frame_idx in range(total_frames):
        arm_mask = arm_masks.get(frame_idx)
        if arm_mask is None:
            arm_mask = np.zeros(frame_shape, dtype=bool)
        object_mask = object_masks.get(frame_idx)
        if object_mask is None:
            object_mask = np.zeros(frame_shape, dtype=bool)
        bool_mask_to_png(arm_mask, mask_root / "arm" / f"frame_{frame_idx:04d}.png")
        bool_mask_to_png(object_mask, mask_root / "object" / f"frame_{frame_idx:04d}.png")


def run_single_prompt(video_frames, model, processor, text_prompt: str, device: str, dtype, max_track_frames: int) -> tuple[dict, dict[int, np.ndarray]]:
    inference_session = processor.init_video_session(
        video=video_frames,
        inference_device=device,
        processing_device="cpu",
        video_storage_device="cpu",
        dtype=dtype,
    )
    inference_session = processor.add_text_prompt(inference_session=inference_session, text=text_prompt)

    frame_metrics = []
    frame_masks: dict[int, np.ndarray] = {}

    for model_outputs in model.propagate_in_video_iterator(
        inference_session=inference_session,
        max_frame_num_to_track=max_track_frames,
    ):
        processed = processor.postprocess_outputs(inference_session, model_outputs)
        object_ids = processed.get("object_ids")
        scores = processed.get("scores")
        masks = processed.get("masks")
        prompt_to_obj_ids = processed.get("prompt_to_obj_ids", {})
        frame_idx = int(model_outputs.frame_idx)

        if object_ids is None or scores is None or masks is None:
            frame_metrics.append({"frame_idx": frame_idx, "has_mask": False, "area_frac": 0.0, "score": 0.0})
            continue

        object_ids_list = [int(x) for x in as_python_list(object_ids)]
        score_list = [float(x) for x in as_python_list(scores)]
        masks = normalize_masks(masks)

        selected_obj_ids = None
        for prompt_key, obj_ids in prompt_to_obj_ids.items():
            if str(prompt_key).strip().lower() == text_prompt.strip().lower():
                selected_obj_ids = {int(x) for x in as_python_list(obj_ids)}
                break
        if selected_obj_ids is None:
            selected_obj_ids = set(object_ids_list)

        selected_indices = [i for i, obj_id in enumerate(object_ids_list) if obj_id in selected_obj_ids]
        if not selected_indices:
            frame_metrics.append({"frame_idx": frame_idx, "has_mask": False, "area_frac": 0.0, "score": 0.0})
            continue

        union_mask = (masks[selected_indices] > 0).any(dim=0).detach().cpu().numpy().astype(bool)
        frame_masks[frame_idx] = union_mask
        area_frac = float(union_mask.mean())
        mean_score = float(np.mean([score_list[i] for i in selected_indices]))
        frame_metrics.append({"frame_idx": frame_idx, "has_mask": True, "area_frac": area_frac, "score": mean_score})

    detected = [m for m in frame_metrics if m["has_mask"]]
    detection_rate = len(detected) / max(1, len(frame_metrics))
    mean_score = float(np.mean([m["score"] for m in detected])) if detected else 0.0
    mean_area_frac = float(np.mean([m["area_frac"] for m in detected])) if detected else 0.0
    quality_score = detection_rate * mean_score * (mean_area_frac ** 0.25 if mean_area_frac > 0 else 0.0)
    metrics = {
        "text_prompt": text_prompt,
        "frames_processed": len(frame_metrics),
        "detection_rate": detection_rate,
        "mean_score": mean_score,
        "mean_area_frac": mean_area_frac,
        "quality_score": quality_score,
    }
    return metrics, frame_masks



def union_mask_dicts(mask_dicts: list[dict[int, np.ndarray]]) -> dict[int, np.ndarray]:
    result: dict[int, np.ndarray] = {}
    for mask_dict in mask_dicts:
        for frame_idx, mask in mask_dict.items():
            if frame_idx in result:
                result[frame_idx] = result[frame_idx] | mask
            else:
                result[frame_idx] = mask.copy()
    return result



def summarize_mask_dict(frame_masks: dict[int, np.ndarray], frames_processed: int, fallback_score: float = 0.0) -> dict:
    detected = [mask for mask in frame_masks.values() if mask.any()]
    detection_rate = len(detected) / max(1, frames_processed)
    mean_area_frac = float(np.mean([mask.mean() for mask in detected])) if detected else 0.0
    quality_score = detection_rate * fallback_score * (mean_area_frac ** 0.25 if mean_area_frac > 0 else 0.0)
    return {
        "frames_processed": frames_processed,
        "detection_rate": detection_rate,
        "mean_score": fallback_score,
        "mean_area_frac": mean_area_frac,
        "quality_score": quality_score,
    }



def dilate_mask(mask: np.ndarray, dilate_px: int) -> np.ndarray:
    if dilate_px <= 0 or not mask.any():
        return mask
    kernel_size = 2 * dilate_px + 1
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)



def clean_target_mask(target_mask: np.ndarray, arm_mask: np.ndarray, arm_dilate_px: int, clean_min_keep_ratio: float) -> np.ndarray:
    if not target_mask.any():
        return target_mask
    arm_mask_dilated = dilate_mask(arm_mask, arm_dilate_px)
    clean = target_mask & (~arm_mask_dilated)
    raw_area = float(target_mask.mean())
    clean_area = float(clean.mean())
    if raw_area > 0 and clean_area / raw_area < clean_min_keep_ratio:
        clean = target_mask & (~arm_mask)
    return clean



def clean_mask_dict(target_masks: dict[int, np.ndarray], arm_masks: dict[int, np.ndarray], arm_dilate_px: int, clean_min_keep_ratio: float) -> dict[int, np.ndarray]:
    clean_masks: dict[int, np.ndarray] = {}
    for frame_idx, target_mask in target_masks.items():
        arm_mask = arm_masks.get(frame_idx, np.zeros_like(target_mask, dtype=bool))
        clean_masks[frame_idx] = clean_target_mask(target_mask, arm_mask, arm_dilate_px, clean_min_keep_ratio)
    return clean_masks



def slugify(text: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return value or "prompt"



def extract_generic_prompt(phrase: str) -> str:
    words = normalize_text(phrase).split()
    if len(words) <= 1:
        return ""
    tail_bigram = " ".join(words[-2:]).lower()
    if tail_bigram in SPECIAL_TAIL_BIGRAMS:
        return " ".join(words[-2:])
    if words[-1].lower() in PART_SUFFIXES:
        return " ".join(words[:-1])
    if len(words) >= 2 and words[0].lower() == "tile" and words[1].lower() == "letter":
        return "tile"
    return words[-1]



def build_candidate_prompts(proposal: dict, instruction: str) -> list[dict]:
    manipulated_target = proposal["manipulated_target"]
    sam_target = proposal["sam_target"]
    target_type = proposal["target_type"]
    instruction_lower = instruction.lower()

    candidates: list[dict] = []
    seen: set[str] = set()

    def add(prompt: str, source: str) -> None:
        prompt = normalize_text(prompt)
        key = prompt.lower()
        if not prompt or key in seen:
            return
        seen.add(key)
        candidates.append({
            "prompt": prompt,
            "source": source,
            "slug": slugify(f"{len(candidates)}_{source}_{prompt}"),
        })

    add(manipulated_target, "manipulated_target")
    add(sam_target, "sam_target")

    generic_prompt = extract_generic_prompt(manipulated_target)
    if target_type in {"object", "container", "surface"}:
        add(generic_prompt, "fallback_generic")

    if target_type == "part":
        add(extract_generic_prompt(sam_target), "fallback_part_parent")
        for term in ["drawer", "door", "lid", "knob", "handle"]:
            if term in instruction_lower or term in manipulated_target.lower() or term in sam_target.lower():
                add(term, "fallback_part_context")
                break

    if target_type == "deformable":
        for term in ["duvet", "blanket", "cloth", "towel", "shirt"]:
            if term in instruction_lower or term in manipulated_target.lower() or term in sam_target.lower():
                add(term, "fallback_deformable_context")
                break
        add(extract_generic_prompt(sam_target), "fallback_deformable_parent")

    if target_type == "surface":
        for term in ["table", "windowsill", "window sill", "seat", "chair"]:
            if term in instruction_lower or term in manipulated_target.lower() or term in sam_target.lower():
                add(term, "fallback_surface_context")
                break

    return candidates



def candidate_rank_key(run: dict):
    clean = run["clean_metrics"]
    return (
        clean["detection_rate"] > 0.0,
        clean["detection_rate"],
        clean["quality_score"],
        clean["mean_area_frac"],
        -run["priority"],
    )


def select_best_candidate(candidate_runs: list[dict]) -> dict:
    best = max(candidate_runs, key=candidate_rank_key)
    if best["clean_metrics"]["detection_rate"] <= 0.0:
        best["mask_source"] = "failed"
    elif best["source"] == "manipulated_target":
        best["mask_source"] = "exact"
    elif best["source"] == "sam_target":
        best["mask_source"] = "sam_target"
    else:
        best["mask_source"] = "fallback"
    return best



def write_final_outputs(out_dir: Path, results: list[dict], args, arm_prompts: list[str], representative_intrinsics: dict) -> None:
    results = sorted(results, key=lambda row: row.get("row_index", 0))
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "episode",
            "episode_file",
            "target_view",
            "instruction",
            "manipulated_target",
            "sam_target",
            "target_type",
            "selected_prompt",
            "selected_stage",
            "mask_source",
            "candidate_prompts",
            "final_detection_rate",
            "final_mean_score",
            "final_mean_area_frac",
            "arm_detection_rate",
            "arm_mean_score",
            "arm_mean_area_frac",
            "gripper_prior_valid_rate",
            "dino_anchor_hits",
            "dino_merged_box",
            "dino_error",
        ])
        for row in results:
            proposal = row["proposal"]
            final_clean = row["final_clean_metrics"]
            arm = row["arm_union_metrics"]
            gripper_prior = row.get("gripper_prior") or {}
            dino_merged_box = row.get("dino_merged_box") or []
            writer.writerow([
                row["episode"],
                row["episode_file"],
                row["target_view"],
                row.get("instruction", ""),
                proposal["manipulated_target"],
                proposal["sam_target"],
                proposal["target_type"],
                row["selected_prompt"],
                row.get("selected_stage", "full_frame"),
                row["mask_source"],
                " | ".join(row["candidate_prompts"]),
                final_clean["detection_rate"],
                final_clean["mean_score"],
                final_clean["mean_area_frac"],
                arm["detection_rate"],
                arm["mean_score"],
                arm["mean_area_frac"],
                gripper_prior.get("valid_rate", ""),
                sum(1 for run in row.get("dino_runs", []) if run.get("selected") is not None),
                "x".join(str(x) for x in dino_merged_box),
                row.get("dino_error", ""),
            ])

    summary = {
        "num_episodes": len(results),
        "compare_results_csv": args.compare_results_csv,
        "instruction_jsonl": args.instruction_jsonl,
        "arm_prompts": arm_prompts,
        "arm_dilate_px": args.arm_dilate_px,
        "clean_min_keep_ratio": args.clean_min_keep_ratio,
        "selection_goal": "maximize detection with semantic proposal plus DINO-to-SAM3 fallback",
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        "dino_fallback_enabled": not args.disable_dino_fallback,
        "roi_fallback_threshold": args.roi_fallback_threshold,
        "dino_box_threshold": args.dino_box_threshold,
        "dino_text_threshold": args.dino_text_threshold,
        "dino_anchor_frames": args.dino_anchor_frames,
        "dino_crop_margin_ratio": args.dino_crop_margin_ratio,
        "save_all_candidate_assets": args.save_all_candidate_assets,
        "representative_intrinsics": representative_intrinsics,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    distributed, rank, local_rank, world_size = init_distributed_context()
    out_dir = ensure_output_dir(args.output_dir)
    arm_prompts = [x.strip() for x in args.arm_prompts.split(",") if x.strip()]
    rows = select_rows(load_compare_rows(Path(args.compare_results_csv)), args.num_episodes, args.sample_mode, args.seed)
    indexed_rows = [(idx, row) for idx, row in enumerate(rows) if idx % world_size == rank]
    droid_tacc_root = Path(args.droid_tacc_root) if args.droid_tacc_root else None
    instruction_map: dict[str, str] = {}
    instruction_jsonl = Path(args.instruction_jsonl) if args.instruction_jsonl else None
    if instruction_jsonl is not None and instruction_jsonl.exists():
        instruction_map = load_instruction_map(instruction_jsonl)
    representative_intrinsics = load_representative_intrinsics(
        Path(args.representative_intrinsics_cache),
        Path(args.intrinsics_json) if args.intrinsics_json else None,
        Path(args.camera_serials_json) if args.camera_serials_json else None,
    )
    qwen_model, qwen_processor = load_qwen(args.qwen_model_path, local_rank if torch.cuda.is_available() else None)
    sam3_model, sam3_processor, sam3_device, sam3_dtype = load_sam3(args.sam3_model_path, args.sam3_dtype, local_rank if torch.cuda.is_available() else None)

    dino_model = None
    dino_processor = None
    dino_device = None
    dino_load_error = ""
    if not args.disable_dino_fallback:
        try:
            dino_model, dino_processor, dino_device = load_dino(args.dino_model_path, local_rank if torch.cuda.is_available() else None)
        except Exception as exc:
            dino_load_error = str(exc)

    dir1 = Path(args.exterior1_dir)
    dir2 = Path(args.exterior2_dir)
    parquet_dir = Path(args.parquet_dir)
    results = []

    for row_index, row in indexed_rows:
        episode_name = row["episode_file"]
        stem = row["episode"]
        target_view = row["better_view"]
        if target_view not in {"exterior_1_left", "exterior_2_left"}:
            continue

        droid_episode = None
        if droid_tacc_root is not None and droid_tacc_root.exists():
            try:
                droid_episode = resolve_episode_from_compare_row(row, droid_tacc_root)
            except (FileNotFoundError, ValueError):
                droid_episode = None

        wrist_path = None
        if droid_episode is not None:
            stem = droid_episode.episode_id
            path1 = droid_episode.exterior1_path
            path2 = droid_episode.exterior2_path
            wrist_path = droid_episode.wrist_path
            instruction = droid_episode.instruction
        else:
            path1 = dir1 / episode_name
            path2 = dir2 / episode_name
            instruction = instruction_map.get(stem, "")

        target_video_path = path1 if target_view == "exterior_1_left" else path2
        frames1 = sample_video_frames(path1, args.proposal_frames)
        frames2 = sample_video_frames(path2, args.proposal_frames)
        proposal_views = [("EXTERIOR 1", frames1), ("EXTERIOR 2", frames2)]
        if wrist_path is not None and wrist_path.exists():
            try:
                proposal_views.append(("WRIST", sample_video_frames(wrist_path, args.proposal_frames)))
            except Exception as exc:
                print(json.dumps({"episode": stem, "warning": f"Failed to load wrist view: {exc}"}), flush=True)
        prompt_image = build_target_object_prompt_image(proposal_views, episode_name, args.proposal_thumb_width)
        prompt_image_path = out_dir / "target_object_proposals" / f"{stem}_proposal.jpg"
        prompt_image.save(prompt_image_path, quality=95)

        proposal, raw_target_output = propose_target_info(
            qwen_model,
            qwen_processor,
            prompt_image_path,
            instruction,
            format_view_summary([title for title, _ in proposal_views]),
            args.proposal_max_new_tokens,
            args.proposal_retry_max_new_tokens,
        )
        candidate_prompts = build_candidate_prompts(proposal, instruction)

        video_frames, _ = load_video(str(target_video_path))
        video_frames = np.asarray(video_frames)
        total_video_frames = len(video_frames)
        if total_video_frames == 0:
            continue
        sampled_video_indices = np.arange(total_video_frames, dtype=int)
        if args.max_track_frames and total_video_frames > args.max_track_frames:
            sampled_video_indices = np.linspace(0, total_video_frames - 1, num=args.max_track_frames, dtype=int)
            video_frames = video_frames[sampled_video_indices]
        frame_h, frame_w = video_frames.shape[1:3]

        arm_prompt_runs = []
        arm_mask_dicts = []
        for arm_prompt in arm_prompts:
            arm_metrics, arm_masks = run_single_prompt(video_frames, sam3_model, sam3_processor, arm_prompt, sam3_device, sam3_dtype, args.max_track_frames)
            arm_prompt_runs.append({"prompt": arm_prompt, "metrics": arm_metrics})
            arm_mask_dicts.append(arm_masks)
        arm_masks = union_mask_dicts(arm_mask_dicts)
        arm_summary = summarize_mask_dict(
            arm_masks,
            max((x["metrics"]["frames_processed"] for x in arm_prompt_runs), default=0),
            fallback_score=max((x["metrics"]["mean_score"] for x in arm_prompt_runs), default=0.0),
        )

        candidate_runs = []
        for priority, candidate in enumerate(candidate_prompts):
            raw_metrics, raw_masks = run_single_prompt(video_frames, sam3_model, sam3_processor, candidate["prompt"], sam3_device, sam3_dtype, args.max_track_frames)
            clean_masks = clean_mask_dict(raw_masks, arm_masks, args.arm_dilate_px, args.clean_min_keep_ratio)
            clean_metrics = summarize_mask_dict(clean_masks, raw_metrics["frames_processed"], fallback_score=raw_metrics["mean_score"])
            candidate_runs.append({
                "prompt": candidate["prompt"],
                "source": candidate["source"],
                "slug": candidate["slug"],
                "priority": priority,
                "stage": "full_frame",
                "raw_metrics": raw_metrics,
                "raw_masks": raw_masks,
                "clean_metrics": clean_metrics,
                "clean_masks": clean_masks,
            })

        standard_best = select_best_candidate(candidate_runs)
        standard_best["selected_stage"] = "full_frame"
        best_candidate = standard_best
        gripper_prior = None
        dino_error = dino_load_error
        dino_runs = []
        dino_candidate_runs = []
        dino_merged_box = None
        sam3_failed_before_dino = standard_best["mask_source"] == "failed"
        should_run_dino_fallback = sam3_failed_before_dino and not args.disable_dino_fallback

        if should_run_dino_fallback:
            parquet_path = parquet_dir / f"{stem}.parquet"
            if dino_load_error:
                dino_error = f"DINO load failed: {dino_load_error}"
            elif not parquet_path.exists():
                dino_error = f"Missing parquet: {parquet_path}"
            else:
                try:
                    gripper_prior = build_gripper_roi_prior(
                        parquet_path=parquet_path,
                        target_view=target_view,
                        video_indices=sampled_video_indices,
                        video_count=total_video_frames,
                        frame_size=(frame_h, frame_w),
                        representative_intrinsics=representative_intrinsics,
                        roi_crop_size_ratio=0.6,
                        roi_crop_min_size=112,
                        roi_gripper_expand_px=24,
                    )
                    anchor_indices = select_anchor_frame_indices(len(video_frames), args.dino_anchor_frames)
                    dino_runs, selected_detections = run_dino_on_anchor_frames(
                        video_frames,
                        candidate_prompts,
                        gripper_prior.get("projected_points"),
                        anchor_indices,
                        dino_model,
                        dino_processor,
                        dino_device,
                        args.dino_box_threshold,
                        args.dino_text_threshold,
                    )
                    dino_merged_box = merge_dino_boxes(selected_detections, (frame_h, frame_w), args.dino_crop_margin_ratio)
                    if dino_merged_box is None:
                        dino_error = "No valid DINO boxes from any anchor frame"
                    else:
                        dino_crop_boxes = [tuple(dino_merged_box)] * len(video_frames)
                        cropped_video_frames = crop_video_frames(video_frames, dino_crop_boxes)
                        cropped_arm_masks = crop_mask_dict(arm_masks, dino_crop_boxes)

                        for priority, candidate in enumerate(candidate_prompts):
                            crop_raw_metrics, crop_raw_masks = run_single_prompt(cropped_video_frames, sam3_model, sam3_processor, candidate["prompt"], sam3_device, sam3_dtype, args.max_track_frames)
                            crop_clean_masks = clean_mask_dict(crop_raw_masks, cropped_arm_masks, args.arm_dilate_px, args.clean_min_keep_ratio)
                            raw_masks = uncrop_mask_dict(crop_raw_masks, dino_crop_boxes, (frame_h, frame_w))
                            clean_masks = uncrop_mask_dict(crop_clean_masks, dino_crop_boxes, (frame_h, frame_w))
                            raw_metrics = summarize_mask_dict(raw_masks, crop_raw_metrics["frames_processed"], fallback_score=crop_raw_metrics["mean_score"])
                            clean_metrics = summarize_mask_dict(clean_masks, crop_raw_metrics["frames_processed"], fallback_score=crop_raw_metrics["mean_score"])
                            dino_candidate_runs.append({
                                "prompt": candidate["prompt"],
                                "source": candidate["source"],
                                "slug": f"dino_{candidate['slug']}",
                                "priority": priority,
                                "stage": "dino_fallback",
                                "raw_metrics": raw_metrics,
                                "raw_masks": raw_masks,
                                "clean_metrics": clean_metrics,
                                "clean_masks": clean_masks,
                                "crop_raw_metrics": crop_raw_metrics,
                            })

                        if dino_candidate_runs:
                            dino_best = select_best_candidate(dino_candidate_runs)
                            dino_best["selected_stage"] = "dino_fallback"
                            if candidate_rank_key(dino_best) > candidate_rank_key(standard_best):
                                best_candidate = dino_best
                                if best_candidate["mask_source"] != "failed":
                                    best_candidate["mask_source"] = f"dino_{best_candidate['mask_source']}"
                except Exception as exc:
                    dino_error = str(exc)

        mask_root = out_dir / "masks" / stem / target_view
        preview_candidates = sorted(set(np.linspace(0, len(video_frames) - 1, num=min(4, len(video_frames)), dtype=int).tolist()))
        preview_root = out_dir / "mask_previews" / stem / target_view
        dino_selected_by_frame = {run["frame_idx"]: run.get("selected") for run in dino_runs if run.get("selected") is not None}
        save_selected_masks(
            mask_root=mask_root,
            arm_masks=arm_masks,
            object_masks=best_candidate["clean_masks"],
            total_frames=len(video_frames),
            frame_shape=(frame_h, frame_w),
        )

        if args.save_all_candidate_assets:
            for frame_idx in preview_candidates:
                frame_np = np.asarray(video_frames[frame_idx]).astype(np.uint8)
                arm_mask = arm_masks.get(frame_idx, np.zeros(frame_np.shape[:2], dtype=bool))
                save_mask_assets(frame_np, arm_mask, mask_root / "arm_debug", preview_root / "arm", frame_idx, color=(0, 255, 0))
                if gripper_prior is not None and frame_idx < len(gripper_prior.get("projected_points", [])):
                    save_dino_preview(
                        frame_np,
                        preview_root / "dino_boxes" / f"frame_{frame_idx:04d}.png",
                        gripper_point_xy=tuple(gripper_prior["projected_points"][frame_idx]),
                        selected_box_xyxy=None if frame_idx not in dino_selected_by_frame else dino_selected_by_frame[frame_idx]["box_xyxy"],
                        merged_box_xyxy=dino_merged_box,
                    )
                for run in candidate_runs:
                    raw_mask = run["raw_masks"].get(frame_idx, np.zeros(frame_np.shape[:2], dtype=bool))
                    clean_mask = run["clean_masks"].get(frame_idx, np.zeros(frame_np.shape[:2], dtype=bool))
                    save_mask_assets(frame_np, raw_mask, mask_root / "candidates" / run["slug"] / "target_raw", preview_root / "candidates" / run["slug"] / "target_raw", frame_idx, color=(255, 0, 0))
                    save_mask_assets(frame_np, clean_mask, mask_root / "candidates" / run["slug"] / "target_clean", preview_root / "candidates" / run["slug"] / "target_clean", frame_idx, color=(0, 128, 255))
                for run in dino_candidate_runs:
                    raw_mask = run["raw_masks"].get(frame_idx, np.zeros(frame_np.shape[:2], dtype=bool))
                    clean_mask = run["clean_masks"].get(frame_idx, np.zeros(frame_np.shape[:2], dtype=bool))
                    save_mask_assets(frame_np, raw_mask, mask_root / "dino_candidates" / run["slug"] / "target_raw", preview_root / "dino_candidates" / run["slug"] / "target_raw", frame_idx, color=(255, 64, 64))
                    save_mask_assets(frame_np, clean_mask, mask_root / "dino_candidates" / run["slug"] / "target_clean", preview_root / "dino_candidates" / run["slug"] / "target_clean", frame_idx, color=(255, 200, 0))

        result = {
            "row_index": row_index,
            "episode": stem,
            "episode_file": episode_name,
            "target_view": target_view,
            "instruction": instruction,
            "proposal": proposal,
            "raw_target_output": raw_target_output,
            "candidate_prompts": [x["prompt"] for x in candidate_prompts],
            "candidate_runs": [
                {
                    "prompt": run["prompt"],
                    "source": run["source"],
                    "slug": run["slug"],
                    "stage": run.get("stage", "full_frame"),
                    "raw_metrics": run["raw_metrics"],
                    "clean_metrics": run["clean_metrics"],
                }
                for run in candidate_runs
            ],
            "dino_candidate_runs": [
                {
                    "prompt": run["prompt"],
                    "source": run["source"],
                    "slug": run["slug"],
                    "stage": run.get("stage", "dino_fallback"),
                    "raw_metrics": run["raw_metrics"],
                    "clean_metrics": run["clean_metrics"],
                    "crop_raw_metrics": run.get("crop_raw_metrics"),
                }
                for run in dino_candidate_runs
            ],
            "selected_prompt": best_candidate["prompt"],
            "selected_stage": best_candidate.get("selected_stage", "full_frame"),
            "sam3_failed_before_dino": sam3_failed_before_dino,
            "mask_source": best_candidate["mask_source"],
            "final_raw_metrics": best_candidate["raw_metrics"],
            "final_clean_metrics": best_candidate["clean_metrics"],
            "arm_prompts": arm_prompts,
            "arm_prompt_runs": arm_prompt_runs,
            "arm_union_metrics": arm_summary,
            "gripper_prior": gripper_prior,
            "dino_runs": dino_runs,
            "dino_merged_box": dino_merged_box,
            "dino_error": dino_error,
        }
        results.append(result)
        print(json.dumps({
            "episode": stem,
            "target_view": target_view,
            "manipulated_target": proposal["manipulated_target"],
            "sam_target": proposal["sam_target"],
            "selected_prompt": best_candidate["prompt"],
            "selected_stage": best_candidate.get("selected_stage", "full_frame"),
            "mask_source": best_candidate["mask_source"],
            "final_detection_rate": best_candidate["clean_metrics"]["detection_rate"],
        }, ensure_ascii=False), flush=True)

    rank_results_path = out_dir / f"results.rank{rank}.jsonl"
    with rank_results_path.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    distributed_barrier(distributed)

    if rank == 0:
        combined_results = []
        for worker_rank in range(world_size):
            partial_path = out_dir / f"results.rank{worker_rank}.jsonl"
            if not partial_path.exists():
                continue
            with partial_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        combined_results.append(json.loads(line))
        write_final_outputs(out_dir, combined_results, args, arm_prompts, representative_intrinsics)
        print(f"[OK] Results written to {out_dir}", flush=True)

    distributed_barrier(distributed)
    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
