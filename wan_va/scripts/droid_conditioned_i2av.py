from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import av
import numpy as np
import torch

from wan_va.wan_va_server import _save_video_artifacts


@dataclass
class EpisodeJob:
    shard: str
    episode_index: int
    prompt: str
    length: int
    cam_high_path: Path
    cam_wrist_path: Path
    object_rgb_path: Path
    object_meta: dict
    data_path: Path | None = None
    arm_rgb_path: Path | None = None


def shard_episode_jobs(jobs: list[EpisodeJob], num_workers: int, worker_index: int) -> list[EpisodeJob]:
    if num_workers <= 0:
        raise ValueError(f"num_workers must be positive, got {num_workers}")
    if worker_index < 0 or worker_index >= num_workers:
        raise ValueError(f"worker_index must be in [0, {num_workers}), got {worker_index}")
    return jobs[worker_index::num_workers]


def read_video_frames(path: Path) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    return frames


def slice_object_condition_window(object_meta: dict, kv_end: int) -> tuple[np.ndarray, np.ndarray]:
    visibility_full = object_meta.get("visibility", [])
    confidence_full = object_meta.get("confidence", [])
    visibility = np.asarray(visibility_full[1:kv_end], dtype=np.float32)
    confidence = np.asarray(confidence_full[1:kv_end], dtype=np.float32)
    if visibility.size == 0:
        visibility = np.ones((max(0, kv_end - 1),), dtype=np.float32)
    if confidence.size == 0:
        confidence = np.ones((max(0, kv_end - 1),), dtype=np.float32)
    return visibility, confidence


def slice_object_condition_range(object_meta: dict, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
    visibility_full = object_meta.get("visibility", [])
    confidence_full = object_meta.get("confidence", [])
    visibility = np.asarray(visibility_full[start:end], dtype=np.float32)
    confidence = np.asarray(confidence_full[start:end], dtype=np.float32)
    if visibility.size == 0:
        visibility = np.ones((max(0, end - start),), dtype=np.float32)
    if confidence.size == 0:
        confidence = np.ones((max(0, end - start),), dtype=np.float32)
    return visibility, confidence


def build_kv_windows(
    num_frames: int,
    raw_window: int = 4,
    first_raw_window: int | None = None,
) -> list[tuple[int, int]]:
    windows: list[tuple[int, int]] = []
    start = 1
    first_window = first_raw_window if first_raw_window is not None else raw_window
    current_window = max(int(first_window), 1)
    while start < num_frames:
        end = min(start + current_window, num_frames)
        windows.append((start, end))
        start = end
        current_window = raw_window
    return windows


def read_episode_actions(path: Path) -> np.ndarray:
    import pandas as pd

    df = pd.read_parquet(path, columns=["action"])
    return np.stack(df["action"].to_list()).astype(np.float32)


def project_droid_actions_to_7d(actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2:
        raise ValueError(f"Expected 2D action array, got shape {actions.shape}")
    if actions.shape[1] == 7:
        return actions
    if actions.shape[1] >= 29:
        return np.concatenate([actions[:, :6], actions[:, 28:29]], axis=1)
    if actions.shape[1] >= 15:
        return np.concatenate([actions[:, :6], actions[:, 14:15]], axis=1)
    raise ValueError(f"Unsupported DROID action width {actions.shape[1]}")


def get_gt_state_chunk(
    actions: np.ndarray,
    latent_start: int,
    frame_chunk_size: int,
    action_per_frame: int,
) -> np.ndarray:
    gt_actions = project_droid_actions_to_7d(actions)
    raw_start = latent_start * action_per_frame
    raw_end = raw_start + frame_chunk_size * action_per_frame
    chunk = gt_actions[raw_start:raw_end]
    required = frame_chunk_size * action_per_frame
    if chunk.shape[0] < required:
        padded = np.zeros((required, gt_actions.shape[1]), dtype=np.float32)
        padded[:chunk.shape[0]] = chunk
        chunk = padded
    return chunk.reshape(frame_chunk_size, action_per_frame, gt_actions.shape[1]).transpose(2, 0, 1)


def estimate_target_latent_frames(num_raw_frames: int, raw_to_latent_stride: int = 4) -> int:
    if num_raw_frames <= 0:
        return 0
    return int(np.ceil(num_raw_frames / raw_to_latent_stride))


def select_state_for_cache(
    *,
    state_source: str,
    predicted_actions: np.ndarray,
    gt_actions: np.ndarray | None,
    latent_start: int,
    frame_chunk_size: int,
    action_per_frame: int,
) -> np.ndarray:
    if state_source == "predicted":
        return predicted_actions
    if state_source == "gt":
        if gt_actions is None:
            raise ValueError("state_source='gt' requires ground-truth actions")
        return get_gt_state_chunk(
            gt_actions,
            latent_start=latent_start,
            frame_chunk_size=frame_chunk_size,
            action_per_frame=action_per_frame,
        )
    raise ValueError(f"Unsupported state_source: {state_source}")


def merge_chunk_predictions(chunks: list[dict]) -> tuple[np.ndarray, torch.Tensor]:
    merged_actions: list[np.ndarray] = []
    merged_latents: list[torch.Tensor] = []
    current_end = 0
    for chunk in sorted(chunks, key=lambda item: item["start"]):
        start = int(chunk["start"])
        actions = chunk["actions"]
        latents = chunk["latents"]
        chunk_frames = latents.shape[2]
        keep_from = max(0, current_end - start)
        if keep_from >= chunk_frames:
            continue
        merged_actions.append(actions[:, keep_from:])
        merged_latents.append(latents[:, :, keep_from:])
        current_end = max(current_end, start + chunk_frames)
    return np.concatenate(merged_actions, axis=1), torch.cat(merged_latents, dim=2)


def load_sample_episode_jobs(sample_root: Path) -> list[EpisodeJob]:
    jobs: list[EpisodeJob] = []
    for shard_dir in sorted(sample_root.glob("shard-*")):
        meta_dir = shard_dir / "meta"
        videos_root = shard_dir / "videos" / "chunk-000"
        episodes = {}
        with (meta_dir / "episodes.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                episodes[int(row["episode_index"])] = row
        object_meta = {}
        with (meta_dir / "object_condition.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                object_meta[int(row["episode_index"])] = row
        for ep_idx, ep in episodes.items():
            jobs.append(
                EpisodeJob(
                    shard=shard_dir.name,
                    episode_index=ep_idx,
                    prompt=ep["tasks"][0],
                    length=int(ep["length"]),
                    cam_high_path=videos_root / "observation.images.cam_high" / f"episode_{ep_idx:06d}.mp4",
                    cam_wrist_path=videos_root / "observation.images.cam_wrist" / f"episode_{ep_idx:06d}.mp4",
                    object_rgb_path=videos_root / "observation.images.object_rgb_high" / f"episode_{ep_idx:06d}.mp4",
                    arm_rgb_path=(
                        videos_root / "observation.images.arm_rgb_high" / f"episode_{ep_idx:06d}.mp4"
                        if (videos_root / "observation.images.arm_rgb_high" / f"episode_{ep_idx:06d}.mp4").exists()
                        else None
                    ),
                    data_path=shard_dir / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet",
                    object_meta=object_meta.get(ep_idx, {}),
                )
            )
    jobs.sort(key=lambda x: (x.shard, x.episode_index))
    return jobs


def run_conditioned_episode(
    model,
    job: EpisodeJob,
    save_root: Path,
    fps: int = 10,
    state_source: str = "predicted",
    read_video_fn: Callable[[Path], list[np.ndarray]] = read_video_frames,
    read_action_fn: Callable[[Path], np.ndarray] = read_episode_actions,
    save_video_fn: Callable[[np.ndarray, str | Path, int], None] = _save_video_artifacts,
) -> dict:
    save_root.mkdir(parents=True, exist_ok=True)

    cam_high = read_video_fn(job.cam_high_path)
    cam_wrist = read_video_fn(job.cam_wrist_path)
    object_rgb = read_video_fn(job.object_rgb_path)
    arm_rgb = read_video_fn(job.arm_rgb_path) if job.arm_rgb_path is not None else None
    gt_actions = None
    if state_source == "gt" and job.data_path is not None:
        gt_actions = read_action_fn(job.data_path)
    if not cam_high or not cam_wrist or not object_rgb:
        raise RuntimeError(f"empty decoded video stream for {job.shard}/episode_{job.episode_index:06d}")

    model._reset(prompt=job.prompt)

    first_obs = {
        "obs": {
            "observation.images.cam_high": cam_high[0],
            "observation.images.cam_wrist": cam_wrist[0],
        }
    }
    action1, latents1 = model._infer(first_obs, frame_st_id=model.frame_st_id)
    pred_chunks = [{"start": 0, "actions": action1, "latents": latents1}]
    target_latent_frames = max(
        latents1.shape[2],
        estimate_target_latent_frames(min(len(cam_high), len(cam_wrist), len(object_rgb))),
    )
    result = {
        "status": "ok",
        "shard": job.shard,
        "episode_index": job.episode_index,
        "prompt": job.prompt,
        "length": job.length,
        "action1_shape": list(action1.shape),
    }
    np.save(save_root / "action1.npy", action1)

    frame_chunk_size = int(getattr(model.job_config, "frame_chunk_size", latents1.shape[2]))
    action_per_frame = int(getattr(model, "action_per_frame", getattr(model.job_config, "action_per_frame", 4)))
    raw_window = frame_chunk_size * action_per_frame
    first_raw_window = max((frame_chunk_size - 1) * action_per_frame, 1)
    kv_windows = build_kv_windows(
        min(len(cam_high), len(cam_wrist), len(object_rgb)),
        raw_window=raw_window,
        first_raw_window=first_raw_window,
    )
    if kv_windows:
        kv_start, kv_end = kv_windows[0]
        kv_obs = [
            {
                "observation.images.cam_high": cam_high[i],
                "observation.images.cam_wrist": cam_wrist[i],
            }
            for i in range(kv_start, kv_end)
        ]
        kv_obj = [object_rgb[i] for i in range(kv_start, kv_end)]
        kv_arm = [arm_rgb[i] for i in range(kv_start, kv_end)] if arm_rgb is not None else None
        visibility, confidence = slice_object_condition_window(job.object_meta, kv_end)
        state_for_cache = select_state_for_cache(
            state_source=state_source,
            predicted_actions=action1,
            gt_actions=gt_actions,
            latent_start=pred_chunks[-1]["start"],
            frame_chunk_size=frame_chunk_size,
            action_per_frame=action_per_frame,
        )
        model._compute_kv_cache(
            {
                "obs": kv_obs,
                "state": state_for_cache,
                "object_rgb_high": kv_obj,
                "object_visibility": visibility,
                "object_confidence": confidence,
                "arm_rgb_high": kv_arm,
            }
        )
        action3, latents3 = model._infer({"obs": kv_obs, "prompt": job.prompt}, frame_st_id=model.frame_st_id)
        pred_chunks.append({"start": int(model.frame_st_id), "actions": action3, "latents": latents3})
        np.save(save_root / "action3.npy", action3)
        result["action3_shape"] = list(action3.shape)
        merged_actions, pred_latent = merge_chunk_predictions(pred_chunks)
        if pred_latent.shape[2] >= target_latent_frames:
            merged_actions = merged_actions[:, :target_latent_frames]
            pred_latent = pred_latent[:, :, :target_latent_frames]
            np.save(save_root / "actions_all.npy", merged_actions)
            result["actions_all_shape"] = list(merged_actions.shape)
            decoded_video = model.decode_one_video(pred_latent, "np")[0]
            save_video_fn(decoded_video, save_root, fps=fps)
            return result

        for kv_start, kv_end in kv_windows[1:]:
            kv_obs = [
                {
                    "observation.images.cam_high": cam_high[i],
                    "observation.images.cam_wrist": cam_wrist[i],
                }
                for i in range(kv_start, kv_end)
            ]
            kv_obj = [object_rgb[i] for i in range(kv_start, kv_end)]
            kv_arm = [arm_rgb[i] for i in range(kv_start, kv_end)] if arm_rgb is not None else None
            visibility, confidence = slice_object_condition_range(job.object_meta, kv_start, kv_end)
            state_for_cache = select_state_for_cache(
                state_source=state_source,
                predicted_actions=pred_chunks[-1]["actions"],
                gt_actions=gt_actions,
                latent_start=pred_chunks[-1]["start"],
                frame_chunk_size=frame_chunk_size,
                action_per_frame=action_per_frame,
            )
            model._compute_kv_cache(
                {
                    "obs": kv_obs,
                    "state": state_for_cache,
                    "object_rgb_high": kv_obj,
                    "object_visibility": visibility,
                    "object_confidence": confidence,
                    "arm_rgb_high": kv_arm,
                }
            )
            next_action, next_latents = model._infer(
                {"obs": kv_obs, "prompt": job.prompt},
                frame_st_id=model.frame_st_id,
            )
            pred_chunks.append(
                {
                    "start": int(model.frame_st_id),
                    "actions": next_action,
                    "latents": next_latents,
                }
            )
            merged_actions, pred_latent = merge_chunk_predictions(pred_chunks)
            if pred_latent.shape[2] >= target_latent_frames:
                break

    merged_actions, pred_latent = merge_chunk_predictions(pred_chunks)
    merged_actions = merged_actions[:, :target_latent_frames]
    pred_latent = pred_latent[:, :, :target_latent_frames]
    np.save(save_root / "actions_all.npy", merged_actions)
    result["actions_all_shape"] = list(merged_actions.shape)
    decoded_video = model.decode_one_video(pred_latent, "np")[0]
    save_video_fn(decoded_video, save_root, fps=fps)
    return result
