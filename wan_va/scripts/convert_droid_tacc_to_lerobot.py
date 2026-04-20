from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

sys.path.append(str(Path(__file__).resolve().parents[2]))

from wan_va.dataset.droid_object_utils import (
    build_segmented_object_rgb,
    collect_mask_backed_episode_records,
    compute_object_visibility_confidence,
    map_droid_single_arm_actions,
    map_droid_single_arm_state,
)


def _read_video_frames(video_path: Path, expected_num_frames: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) != expected_num_frames:
        raise ValueError(
            f"Video frame count mismatch for {video_path}: "
            f"expected {expected_num_frames}, found {len(frames)}"
        )
    return frames


def _load_mask_frames(mask_dir: Path, expected_num_frames: int) -> list[np.ndarray]:
    frames = []
    for frame_id in range(expected_num_frames):
        mask_path = mask_dir / f"frame_{frame_id:04d}.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Missing mask frame: {mask_path}")
        frames.append(mask)
    return frames


def _build_features(height: int, width: int) -> dict:
    video_shape = (3, height, width)
    return {
        "observation.images.cam_high": {
            "dtype": "video",
            "shape": video_shape,
            "names": ["rgb", "height", "width"],
        },
        "observation.images.cam_wrist": {
            "dtype": "video",
            "shape": video_shape,
            "names": ["rgb", "height", "width"],
        },
        "observation.images.object_rgb_high": {
            "dtype": "video",
            "shape": video_shape,
            "names": ["rgb", "height", "width"],
        },
        "action": {
            "dtype": "float32",
            "shape": (30,),
            "names": {"motors": ["none"] * 30},
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (30,),
            "names": {"motors": ["none"] * 30},
        },
    }


def _augment_episode_metadata(dataset_root: Path, object_meta_records: list[dict]) -> None:
    episodes_path = dataset_root / "meta" / "episodes.jsonl"
    episode_updates = {record["episode_index"]: record for record in object_meta_records}

    lines_out = []
    with episodes_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            episode_index = payload["episode_index"]
            payload["action_config"] = [
                {
                    "start_frame": 0,
                    "end_frame": payload["length"],
                    "action_text": payload["tasks"][0] if payload["tasks"] else "",
                }
            ]
            object_record = episode_updates[episode_index]
            payload["object_view"] = object_record["object_view"]
            lines_out.append(json.dumps(payload))

    episodes_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")

    object_meta_path = dataset_root / "meta" / "object_condition.jsonl"
    with object_meta_path.open("w", encoding="utf-8") as handle:
        for record in object_meta_records:
            handle.write(json.dumps(record) + "\n")


def _select_episode_records_for_shard(
    episode_records: list[dict],
    shard_rank: int,
    shard_count: int,
) -> list[dict]:
    if shard_count <= 0:
        raise ValueError(f"shard_count must be positive, got {shard_count}")
    if shard_rank < 0 or shard_rank >= shard_count:
        raise ValueError(
            f"shard_rank must be in [0, {shard_count}), got {shard_rank}"
        )
    return episode_records[shard_rank::shard_count]


def convert_dataset(
    droid_tacc_root: Path,
    outputs_root: Path,
    dataset_root: Path,
    repo_id: str,
    robot_type: str = "droid_single_arm",
    shard_rank: int = 0,
    shard_count: int = 1,
) -> None:
    episode_records = collect_mask_backed_episode_records(droid_tacc_root, outputs_root)
    episode_records = _select_episode_records_for_shard(
        episode_records,
        shard_rank=shard_rank,
        shard_count=shard_count,
    )
    if not episode_records:
        raise ValueError("No mask-backed DROID episodes were found")

    sample_frames = _read_video_frames(
        episode_records[0]["cam_high_path"], episode_records[0]["video_length"]
    )
    height, width = sample_frames[0].shape[:2]

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=5,
        features=_build_features(height, width),
        root=dataset_root,
        robot_type=robot_type,
        use_videos=True,
        video_backend="pyav",
    )

    object_meta_records = []
    for dataset_episode_index, record in enumerate(episode_records):
        payload = json.loads(record["annotation_path"].read_text(encoding="utf-8"))
        num_frames = record["video_length"]
        cam_high_frames = sample_frames if dataset_episode_index == 0 else _read_video_frames(
            record["cam_high_path"], num_frames
        )
        cam_wrist_frames = _read_video_frames(record["cam_wrist_path"], num_frames)
        mask_frames = _load_mask_frames(record["object_mask_dir"], num_frames)

        action, _ = map_droid_single_arm_actions(
            np.asarray(payload["action.cartesian_position"], dtype=np.float32),
            np.asarray(payload["action.joint_position"], dtype=np.float32),
            np.asarray(payload["action.gripper_position"], dtype=np.float32),
            arm="left",
        )
        state = map_droid_single_arm_state(
            np.asarray(payload["observation.state.cartesian_position"], dtype=np.float32),
            np.asarray(payload["observation.state.joint_position"], dtype=np.float32),
            np.asarray(payload["observation.state.gripper_position"], dtype=np.float32),
            arm="left",
        )

        visibility = []
        confidence = []
        task = record["instruction"]
        for frame_id in range(num_frames):
            object_frame = build_segmented_object_rgb(cam_high_frames[frame_id], mask_frames[frame_id])
            visible, conf = compute_object_visibility_confidence(mask_frames[frame_id])
            visibility.append(visible)
            confidence.append(conf)
            dataset.add_frame(
                {
                    "observation.images.cam_high": cam_high_frames[frame_id],
                    "observation.images.cam_wrist": cam_wrist_frames[frame_id],
                    "observation.images.object_rgb_high": object_frame,
                    "action": action[frame_id],
                    "observation.state": state[frame_id],
                },
                task=task,
                timestamp=frame_id / 5.0,
            )

        dataset.save_episode()
        object_meta_records.append(
            {
                "episode_index": dataset_episode_index,
                "source_episode_id": record["episode_id"],
                "object_view": record["cam_high_view"],
                "visibility": visibility,
                "confidence": confidence,
            }
        )

    _augment_episode_metadata(dataset_root, object_meta_records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--droid-tacc-root",
        type=Path,
        default=Path("/scratch/project/prj-02-phai-lab/lulin/droid_tacc"),
    )
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=Path("/scratch/project/prj-02-phai-lab/lulin/fewshotWM/propose/outputs"),
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo-id", type=str, default="droid_object_conditioned_lerobot")
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    convert_dataset(
        droid_tacc_root=args.droid_tacc_root,
        outputs_root=args.outputs_root,
        dataset_root=args.dataset_root,
        repo_id=args.repo_id,
        shard_rank=args.shard_rank,
        shard_count=args.shard_count,
    )


if __name__ == "__main__":
    main()
