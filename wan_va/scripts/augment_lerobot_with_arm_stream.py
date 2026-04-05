from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import av
import numpy as np
from PIL import Image

from wan_va.dataset.droid_object_utils import build_segmented_object_rgb


ARM_VIDEO_KEY = "observation.images.arm_rgb_high"


def read_video_frames(path: Path) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    if not frames:
        raise RuntimeError(f"No frames found in {path}")
    return frames


def read_mask_frames(mask_dir: Path) -> list[np.ndarray]:
    frame_paths = sorted(mask_dir.glob("frame_*.png"))
    if not frame_paths:
        frame_paths = sorted(mask_dir.glob("*.png"))
    if not frame_paths:
        raise FileNotFoundError(f"No mask frames found under {mask_dir}")
    return [np.asarray(Image.open(path).convert("L")) for path in frame_paths]


def render_masked_frames(frames: list[np.ndarray], masks: list[np.ndarray]) -> list[np.ndarray]:
    if len(frames) != len(masks):
        raise ValueError(f"Frame/mask length mismatch: {len(frames)} vs {len(masks)}")
    return [build_segmented_object_rgb(frame, mask).astype(np.uint8) for frame, mask in zip(frames, masks)]


def write_mp4(path: Path, frames: list[np.ndarray], fps: int = 5) -> None:
    if not frames:
        raise ValueError(f"Cannot write empty video to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for frame in frames:
            video_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def load_object_condition_records(shard_root: Path) -> list[dict]:
    object_condition_path = shard_root / "meta" / "object_condition.jsonl"
    with object_condition_path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def find_arm_mask_dir(propose_root: Path, source_episode_id: int, object_view: str) -> Path:
    mask_dir = propose_root / "masks" / str(source_episode_id) / object_view / "arm"
    if mask_dir.is_dir():
        return mask_dir
    matches = sorted(propose_root.glob(f"*/masks/{source_episode_id}/{object_view}/arm"))
    if not matches:
        raise FileNotFoundError(
            f"Could not find arm mask dir for source episode {source_episode_id} and view {object_view}"
        )
    return matches[0]


def ensure_arm_feature_in_info(info_path: Path) -> None:
    info = json.loads(info_path.read_text(encoding="utf-8"))
    features = info.setdefault("features", {})
    if ARM_VIDEO_KEY not in features:
        features[ARM_VIDEO_KEY] = dict(features["observation.images.cam_high"])
    info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def augment_shard_with_arm_stream(shard_root: Path, propose_root: Path) -> None:
    ensure_arm_feature_in_info(shard_root / "meta" / "info.json")
    records = load_object_condition_records(shard_root)
    videos_root = shard_root / "videos"
    for record in records:
        episode_index = int(record["episode_index"])
        source_episode_id = int(record["source_episode_id"])
        object_view = record["object_view"]
        chunk_id = episode_index // 1000
        cam_high_path = (
            videos_root / f"chunk-{chunk_id:03d}" / "observation.images.cam_high" / f"episode_{episode_index:06d}.mp4"
        )
        arm_video_path = (
            videos_root / f"chunk-{chunk_id:03d}" / ARM_VIDEO_KEY / f"episode_{episode_index:06d}.mp4"
        )
        if arm_video_path.exists():
            continue
        arm_mask_dir = find_arm_mask_dir(propose_root, source_episode_id=source_episode_id, object_view=object_view)
        frames = read_video_frames(cam_high_path)
        masks = read_mask_frames(arm_mask_dir)
        rendered = render_masked_frames(frames, masks)
        write_mp4(arm_video_path, rendered, fps=5)


def augment_dataset_with_arm_stream(src_dataset_root: Path, dst_dataset_root: Path, propose_root: Path) -> None:
    if not src_dataset_root.is_dir():
        raise NotADirectoryError(f"Missing source dataset root: {src_dataset_root}")
    if dst_dataset_root.exists():
        raise FileExistsError(f"Destination dataset root already exists: {dst_dataset_root}")
    shutil.copytree(src_dataset_root, dst_dataset_root)
    for shard_root in sorted(dst_dataset_root.glob("shard-*")):
        augment_shard_with_arm_stream(shard_root=shard_root, propose_root=propose_root)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-dataset-root", type=Path, required=True)
    parser.add_argument("--dst-dataset-root", type=Path, required=True)
    parser.add_argument("--propose-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    augment_dataset_with_arm_stream(
        src_dataset_root=args.src_dataset_root,
        dst_dataset_root=args.dst_dataset_root,
        propose_root=args.propose_root,
    )


if __name__ == "__main__":
    main()
