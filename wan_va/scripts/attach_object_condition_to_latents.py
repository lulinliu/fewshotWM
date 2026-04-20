from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch


LATENT_FILE_RE = re.compile(
    r"episode_(?P<episode_index>\d{6})_(?P<start_frame>\d+)_(?P<end_frame>\d+)\.pth$"
)


def _load_object_condition_index(dataset_root: Path) -> dict[int, dict]:
    object_meta_path = dataset_root / "meta" / "object_condition.jsonl"
    index = {}
    with object_meta_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            index[int(record["episode_index"])] = record
    return index


def _iter_object_latent_paths(dataset_root: Path, object_video_key: str) -> list[Path]:
    latent_root = dataset_root / "latents"
    return sorted(latent_root.glob(f"chunk-*/{object_video_key}/episode_*.pth"))


def _parse_latent_path(latent_path: Path) -> tuple[int, int, int]:
    match = LATENT_FILE_RE.match(latent_path.name)
    if match is None:
        raise ValueError(f"Unexpected latent filename: {latent_path.name}")
    return (
        int(match.group("episode_index")),
        int(match.group("start_frame")),
        int(match.group("end_frame")),
    )


def _attach_record_to_latent(latent_path: Path, object_record: dict, start_frame: int, end_frame: int) -> None:
    payload = torch.load(latent_path, weights_only=False)
    if "frame_ids" not in payload:
        raise ValueError(f"{latent_path} is missing frame_ids")

    frame_ids = payload["source_frame_ids"] if "source_frame_ids" in payload else payload["frame_ids"]
    if not frame_ids:
        raise ValueError(f"{latent_path} has empty frame_ids")
    if min(frame_ids) < start_frame or max(frame_ids) >= end_frame:
        raise ValueError(
            f"{latent_path} has frame_ids outside segment [{start_frame}, {end_frame}): {frame_ids}"
        )

    visibility = torch.tensor(
        [object_record["visibility"][frame_id] for frame_id in frame_ids],
        dtype=torch.float32,
    )
    confidence = torch.tensor(
        [object_record["confidence"][frame_id] for frame_id in frame_ids],
        dtype=torch.float32,
    )
    payload["visibility"] = visibility
    payload["confidence"] = confidence
    payload["start_frame"] = start_frame
    payload["end_frame"] = end_frame
    torch.save(payload, latent_path)


def attach_object_condition_to_latents(
    dataset_root: Path,
    object_video_key: str = "observation.images.object_rgb_high",
) -> list[Path]:
    dataset_root = Path(dataset_root)
    object_index = _load_object_condition_index(dataset_root)
    updated_paths = []

    for latent_path in _iter_object_latent_paths(dataset_root, object_video_key):
        episode_index, start_frame, end_frame = _parse_latent_path(latent_path)
        if episode_index not in object_index:
            raise KeyError(f"No object condition metadata found for episode {episode_index}")
        _attach_record_to_latent(
            latent_path,
            object_record=object_index[episode_index],
            start_frame=start_frame,
            end_frame=end_frame,
        )
        updated_paths.append(latent_path)

    return updated_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--object-video-key",
        type=str,
        default="observation.images.object_rgb_high",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    updated_paths = attach_object_condition_to_latents(
        dataset_root=args.dataset_root,
        object_video_key=args.object_video_key,
    )
    print(f"Updated {len(updated_paths)} object latent files")


if __name__ == "__main__":
    main()
