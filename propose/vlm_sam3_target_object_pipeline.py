#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    Sam3VideoModel,
    Sam3VideoProcessor,
)
from transformers.video_utils import load_video


PROPOSE_DIR = Path(__file__).resolve().parent


TARGET_OBJECT_PROMPT = """You are given synchronized frames from two exterior camera views of the same robot manipulation episode.

Your task is to identify the primary target object being manipulated, approached, or intended to be manipulated by the robot.

Rules:
- Return a short, concrete noun phrase.
- Prefer the object the robot interacts with, not the robot, gripper, table, or background.
- If there are multiple objects, choose the single most relevant manipulated object.

Return valid JSON only:
{"target_object":"short noun phrase","reason":"short reason"}
"""



def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Qwen3VL -> target object text -> SAM3 video segmentation pipeline.')
    p.add_argument('--qwen-model-path', default='/DATA2/lulin2/hf_cache/Qwen3-VL-8B-Instruct')
    p.add_argument('--sam3-model-path', default='/DATA2/lulin2/oneshotWM/lingbot-va/propose/sam_cache')
    p.add_argument('--exterior1-dir', default='/DATA/dayou/droid/videos/chunk-000/observation.images.exterior_1_left')
    p.add_argument('--exterior2-dir', default='/DATA/dayou/droid/videos/chunk-000/observation.images.exterior_2_left')
    p.add_argument('--num-episodes', type=int, default=5)
    p.add_argument('--sample-mode', choices=['first', 'random'], default='first')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--proposal-frames', type=int, default=4)
    p.add_argument('--proposal-thumb-width', type=int, default=192)
    p.add_argument('--max-track-frames', type=int, default=96)
    p.add_argument('--sam3-dtype', choices=['bfloat16', 'float16', 'float32'], default='bfloat16')
    p.add_argument('--output-dir', default='')
    return p.parse_args()



def ensure_output_dir(output_dir_arg: str) -> Path:
    if output_dir_arg:
        out_dir = Path(output_dir_arg)
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        out_dir = Path('/DATA2/lulin2/oneshotWM/lingbot-va/propose/outputs') / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'target_object_proposals').mkdir(parents=True, exist_ok=True)
    (out_dir / 'mask_previews').mkdir(parents=True, exist_ok=True)
    return out_dir



def collect_episode_names(dir1: Path, dir2: Path) -> list[str]:
    common = sorted({p.name for p in dir1.glob('*.mp4')} & {p.name for p in dir2.glob('*.mp4')})
    if not common:
        raise RuntimeError('No paired mp4 files found.')
    return common



def select_episode_names(common_names: list[str], num_episodes: int, sample_mode: str, seed: int) -> list[str]:
    if num_episodes > len(common_names):
        raise ValueError(f'Requested {num_episodes} but only {len(common_names)} paired videos exist.')
    if sample_mode == 'first':
        return common_names[:num_episodes]
    rng = random.Random(seed)
    return sorted(rng.sample(common_names, num_episodes))



def sample_video_frames(video_path: Path, num_frames: int) -> list[Image.Image]:
    with av.open(str(video_path)) as container:
        frames = [frame.to_ndarray(format='rgb24') for frame in container.decode(video=0)]
    if not frames:
        raise RuntimeError(f'No decodable frames in {video_path}')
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
    canvas = Image.new('RGB', (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    draw.text((padding, 6), title, fill=(10, 10, 10), font=font)
    for idx, frame in enumerate(frames):
        x = padding + idx * (thumb_width + padding)
        y = title_height + padding
        thumb = frame.resize((thumb_width, thumb_height), Image.Resampling.BICUBIC)
        canvas.paste(thumb, (x, y))
    return canvas



def build_target_object_prompt_image(frames1: list[Image.Image], frames2: list[Image.Image], episode_name: str, thumb_width: int) -> Image.Image:
    font = ImageFont.load_default()
    sheet1 = build_contact_sheet(frames1, 'EXTERIOR 1', thumb_width)
    sheet2 = build_contact_sheet(frames2, 'EXTERIOR 2', thumb_width)
    gap = 24
    header = 48
    width = max(sheet1.width, sheet2.width) + gap * 2
    height = header + sheet1.height + sheet2.height + gap * 3
    canvas = Image.new('RGB', (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 10), f'{episode_name}: identify the manipulated target object', fill=(0, 0, 0), font=font)
    draw.text((gap, 28), 'Use both views together. Output one short noun phrase.', fill=(60, 60, 60), font=font)
    canvas.paste(sheet1, (gap, header))
    canvas.paste(sheet2, (gap, header + sheet1.height + gap))
    return canvas



def extract_json(raw_text: str) -> dict:
    text = raw_text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fenced = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, flags=re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))
    inline = re.search(r'(\{.*\})', text, flags=re.DOTALL)
    if inline:
        return json.loads(inline.group(1))
    raise ValueError(f'Could not parse JSON from: {raw_text}')



def move_inputs_to_device(inputs, device):
    for key, value in list(inputs.items()):
        if hasattr(value, 'to'):
            inputs[key] = value.to(device)
    return inputs



def load_qwen(qwen_model_path: str):
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        qwen_model_path,
        torch_dtype=dtype,
        device_map='auto',
        local_files_only=True,
    )
    processor = AutoProcessor.from_pretrained(qwen_model_path, local_files_only=True)
    return model, processor



def load_sam3(sam3_model_path: str, sam3_dtype: str):
    dtype = getattr(torch, sam3_dtype)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = Sam3VideoModel.from_pretrained(sam3_model_path, local_files_only=True)
    model = model.to(device=device, dtype=dtype)
    processor = Sam3VideoProcessor.from_pretrained(sam3_model_path, local_files_only=True)
    return model, processor, device, dtype



def propose_target_object(model, processor, prompt_image_path: Path) -> tuple[str, str]:
    messages = [{
        'role': 'user',
        'content': [
            {'type': 'image', 'image': str(prompt_image_path)},
            {'type': 'text', 'text': TARGET_OBJECT_PROMPT},
        ],
    }]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors='pt',
    )
    model_device = next(model.parameters()).device
    inputs = move_inputs_to_device(inputs, model_device)
    generated_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    prompt_length = inputs['input_ids'].shape[1]
    trimmed = generated_ids[:, prompt_length:]
    output_text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    parsed = extract_json(output_text)
    return parsed['target_object'].strip(), output_text



def normalize_masks(masks: torch.Tensor) -> torch.Tensor:
    if masks.ndim == 4:
        masks = masks.squeeze(1)
    return masks


def as_python_list(value):
    if value is None:
        return []
    if hasattr(value, 'tolist'):
        return value.tolist()
    return list(value)



def save_mask_preview(frame, union_mask: torch.Tensor, out_path: Path) -> None:
    if isinstance(frame, torch.Tensor):
        frame_np = frame.cpu().numpy()
    else:
        frame_np = np.asarray(frame)
    if frame_np.dtype != np.uint8:
        frame_np = np.clip(frame_np, 0, 255).astype(np.uint8)
    mask_np = union_mask.detach().cpu().numpy() > 0
    overlay = frame_np.copy()
    overlay[mask_np] = (0.6 * overlay[mask_np] + 0.4 * np.array([255, 0, 0])).astype(np.uint8)
    Image.fromarray(overlay).save(out_path)



def run_sam3_on_video(model, processor, video_path: Path, text_prompt: str, device: str, dtype, max_track_frames: int, preview_dir: Path) -> dict:
    video_frames, _ = load_video(str(video_path))
    total_video_frames = len(video_frames)
    if max_track_frames and total_video_frames > max_track_frames:
        sample_idx = np.linspace(0, total_video_frames - 1, num=max_track_frames, dtype=int)
        video_frames = video_frames[sample_idx]
    inference_session = processor.init_video_session(
        video=video_frames,
        inference_device=device,
        processing_device='cpu',
        video_storage_device='cpu',
        dtype=dtype,
    )
    inference_session = processor.add_text_prompt(inference_session=inference_session, text=text_prompt)

    frame_metrics = []
    prompt_to_track_scores = defaultdict(list)
    prompt_to_track_area = defaultdict(list)
    preview_candidates = set(np.linspace(0, len(video_frames) - 1, num=min(4, len(video_frames)), dtype=int).tolist())

    preview_dir.mkdir(parents=True, exist_ok=True)

    for model_outputs in model.propagate_in_video_iterator(
        inference_session=inference_session,
        max_frame_num_to_track=max_track_frames,
    ):
        processed = processor.postprocess_outputs(inference_session, model_outputs)
        object_ids = processed.get('object_ids')
        scores = processed.get('scores')
        masks = processed.get('masks')
        prompt_to_obj_ids = processed.get('prompt_to_obj_ids', {})
        if object_ids is None or scores is None or masks is None:
            frame_metrics.append({'frame_idx': model_outputs.frame_idx, 'has_mask': False, 'area_frac': 0.0, 'score': 0.0})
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
            frame_metrics.append({'frame_idx': model_outputs.frame_idx, 'has_mask': False, 'area_frac': 0.0, 'score': 0.0})
            continue

        selected_masks = masks[selected_indices]
        union_mask = (selected_masks > 0).any(dim=0)
        area_frac = float(union_mask.float().mean().item())
        mean_score = float(np.mean([score_list[i] for i in selected_indices]))
        frame_metrics.append({'frame_idx': model_outputs.frame_idx, 'has_mask': True, 'area_frac': area_frac, 'score': mean_score})

        for i in selected_indices:
            prompt_to_track_scores[object_ids_list[i]].append(score_list[i])
            prompt_to_track_area[object_ids_list[i]].append(float((masks[i] > 0).float().mean().item()))

        if model_outputs.frame_idx in preview_candidates:
            save_mask_preview(video_frames[model_outputs.frame_idx], union_mask, preview_dir / f'frame_{model_outputs.frame_idx:04d}.png')

    detected = [m for m in frame_metrics if m['has_mask']]
    detection_rate = len(detected) / max(1, len(frame_metrics))
    mean_score = float(np.mean([m['score'] for m in detected])) if detected else 0.0
    mean_area_frac = float(np.mean([m['area_frac'] for m in detected])) if detected else 0.0
    quality_score = detection_rate * mean_score * (mean_area_frac ** 0.25 if mean_area_frac > 0 else 0.0)

    track_summaries = []
    for obj_id in sorted(prompt_to_track_scores):
        track_summaries.append({
            'object_id': obj_id,
            'mean_score': float(np.mean(prompt_to_track_scores[obj_id])),
            'mean_area_frac': float(np.mean(prompt_to_track_area[obj_id])),
            'num_frames': len(prompt_to_track_scores[obj_id]),
        })

    return {
        'video_path': str(video_path),
        'text_prompt': text_prompt,
        'frames_processed': len(frame_metrics),
        'detection_rate': detection_rate,
        'mean_score': mean_score,
        'mean_area_frac': mean_area_frac,
        'quality_score': quality_score,
        'track_summaries': track_summaries,
    }



def choose_better_view(metrics1: dict, metrics2: dict) -> str:
    if metrics1['quality_score'] > metrics2['quality_score']:
        return 'exterior_1_left'
    if metrics2['quality_score'] > metrics1['quality_score']:
        return 'exterior_2_left'
    return 'tie'



def main() -> None:
    args = parse_args()
    out_dir = ensure_output_dir(args.output_dir)
    qwen_model, qwen_processor = load_qwen(args.qwen_model_path)
    sam3_model, sam3_processor, sam3_device, sam3_dtype = load_sam3(args.sam3_model_path, args.sam3_dtype)

    dir1 = Path(args.exterior1_dir)
    dir2 = Path(args.exterior2_dir)
    common_names = collect_episode_names(dir1, dir2)
    selected_names = select_episode_names(common_names, args.num_episodes, args.sample_mode, args.seed)

    results = []
    for episode_name in selected_names:
        stem = Path(episode_name).stem
        path1 = dir1 / episode_name
        path2 = dir2 / episode_name
        frames1 = sample_video_frames(path1, args.proposal_frames)
        frames2 = sample_video_frames(path2, args.proposal_frames)
        prompt_image = build_target_object_prompt_image(frames1, frames2, episode_name, args.proposal_thumb_width)
        prompt_image_path = out_dir / 'target_object_proposals' / f'{stem}_proposal.jpg'
        prompt_image.save(prompt_image_path, quality=95)

        target_object, raw_target_object_output = propose_target_object(qwen_model, qwen_processor, prompt_image_path)

        metrics1 = run_sam3_on_video(
            sam3_model,
            sam3_processor,
            path1,
            target_object,
            sam3_device,
            sam3_dtype,
            args.max_track_frames,
            out_dir / 'mask_previews' / stem / 'exterior_1_left',
        )
        metrics2 = run_sam3_on_video(
            sam3_model,
            sam3_processor,
            path2,
            target_object,
            sam3_device,
            sam3_dtype,
            args.max_track_frames,
            out_dir / 'mask_previews' / stem / 'exterior_2_left',
        )

        better_view = choose_better_view(metrics1, metrics2)
        result = {
            'episode': stem,
            'episode_file': episode_name,
            'target_object': target_object,
            'raw_target_object_output': raw_target_object_output,
            'exterior_1_metrics': metrics1,
            'exterior_2_metrics': metrics2,
            'better_view': better_view,
        }
        results.append(result)
        print(json.dumps({'episode': stem, 'target_object': target_object, 'better_view': better_view}, ensure_ascii=False), flush=True)

    with (out_dir / 'results.jsonl').open('w', encoding='utf-8') as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

    with (out_dir / 'results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'episode',
            'target_object',
            'better_view',
            'ext1_detection_rate',
            'ext1_mean_score',
            'ext1_mean_area_frac',
            'ext1_quality_score',
            'ext2_detection_rate',
            'ext2_mean_score',
            'ext2_mean_area_frac',
            'ext2_quality_score',
        ])
        for row in results:
            m1 = row['exterior_1_metrics']
            m2 = row['exterior_2_metrics']
            writer.writerow([
                row['episode'],
                row['target_object'],
                row['better_view'],
                m1['detection_rate'],
                m1['mean_score'],
                m1['mean_area_frac'],
                m1['quality_score'],
                m2['detection_rate'],
                m2['mean_score'],
                m2['mean_area_frac'],
                m2['quality_score'],
            ])

    summary = {
        'num_episodes': len(results),
        'counts': {
            'exterior_1_left': sum(1 for r in results if r['better_view'] == 'exterior_1_left'),
            'exterior_2_left': sum(1 for r in results if r['better_view'] == 'exterior_2_left'),
            'tie': sum(1 for r in results if r['better_view'] == 'tie'),
        },
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(f'[OK] Results written to {out_dir}', flush=True)


if __name__ == '__main__':
    main()
