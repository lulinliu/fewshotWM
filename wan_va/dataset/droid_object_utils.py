from __future__ import annotations

import json
from pathlib import Path

import numpy as np


VALID_TARGET_VIEWS = ("exterior_1_left", "exterior_2_left")


def _iter_annotation_paths(data_root: Path):
    for split in ("train", "val"):
        yield from sorted((data_root / "annotation" / split).glob("*.json"))


def _find_annotation_path(data_root: Path, episode_id: int) -> Path:
    for split in ("train", "val"):
        candidate = data_root / "annotation" / split / f"{episode_id}.json"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find annotation for episode {episode_id}")


def _load_annotation(annotation_path: Path) -> dict:
    return json.loads(annotation_path.read_text(encoding="utf-8"))


def _find_episode_mask_dirs(outputs_root: Path, episode_id: int) -> list[Path]:
    matches = []
    for view_name in VALID_TARGET_VIEWS:
        pattern = f"*/masks/{episode_id}/{view_name}/object"
        matches.extend(sorted(outputs_root.glob(pattern)))
    return matches


def _index_mask_dirs(outputs_root: Path) -> dict[int, list[Path]]:
    index = {}
    for mask_dir in outputs_root.glob("*/masks/*/*/object"):
        try:
            episode_id = int(mask_dir.parent.parent.name)
        except ValueError:
            continue
        index.setdefault(episode_id, []).append(mask_dir)
    return index


def _resolve_target_view(mask_dirs: list[Path], episode_id: int) -> tuple[str, Path]:
    if not mask_dirs:
        raise FileNotFoundError(f"No object mask directory found for episode {episode_id}")

    view_names = {mask_dir.parent.name for mask_dir in mask_dirs}
    if len(view_names) != 1:
        raise ValueError(
            f"Episode {episode_id} has conflicting target views: {sorted(view_names)}"
        )
    return next(iter(view_names)), mask_dirs[0]


def _validate_mask_frames(mask_dir: Path, expected_num_frames: int) -> bool:
    frame_paths = sorted(mask_dir.glob("frame_*.png"))
    if len(frame_paths) != expected_num_frames:
        return False
    return True


def collect_mask_backed_episode_records(data_root: Path, outputs_root: Path) -> list[dict]:
    records = []
    mask_index = _index_mask_dirs(outputs_root)
    for episode_id in sorted(mask_index):
        annotation_path = _find_annotation_path(data_root, episode_id)
        payload = _load_annotation(annotation_path)
        mask_dirs = sorted(mask_index.get(episode_id, []))
        if not mask_dirs:
            continue

        view_name, mask_dir = _resolve_target_view(mask_dirs, episode_id)
        if not _validate_mask_frames(mask_dir, int(payload["video_length"])):
            continue

        split = annotation_path.parent.name
        videos = payload.get("videos") or []
        if len(videos) < 3:
            raise ValueError(f"Expected three videos for episode {episode_id}")

        exterior_index = 0 if view_name == "exterior_1_left" else 1
        cam_high_path = data_root / videos[exterior_index]["video_path"]
        cam_wrist_path = data_root / videos[2]["video_path"]
        if not cam_high_path.exists():
            raise FileNotFoundError(f"Missing selected exterior video: {cam_high_path}")
        if not cam_wrist_path.exists():
            raise FileNotFoundError(f"Missing wrist video: {cam_wrist_path}")

        records.append(
            {
                "episode_id": episode_id,
                "split": split,
                "annotation_path": annotation_path,
                "cam_high_view": view_name,
                "cam_high_path": cam_high_path,
                "cam_wrist_path": cam_wrist_path,
                "object_mask_dir": mask_dir,
                "instruction": ((payload.get("texts") or [""])[0]).strip(),
                "video_length": int(payload["video_length"]),
            }
        )
    return records


def build_segmented_object_rgb(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    binary_mask = (mask > 0).astype(rgb.dtype)
    if binary_mask.ndim == 2:
        binary_mask = binary_mask[..., None]
    return rgb * binary_mask


def compute_object_visibility_confidence(mask: np.ndarray) -> tuple[float, float]:
    binary_mask = (mask > 0).astype(np.uint8)
    if binary_mask.ndim == 3:
        binary_mask = binary_mask[..., 0]

    foreground = float(binary_mask.sum())
    if foreground <= 0:
        return 0.0, 0.0

    area_fraction = foreground / float(binary_mask.size)
    ys, xs = np.where(binary_mask > 0)
    height = float(ys.max() - ys.min() + 1)
    width = float(xs.max() - xs.min() + 1)
    bbox_area = max(height * width, 1.0)
    compactness = foreground / bbox_area
    confidence = float(np.clip(np.sqrt(area_fraction * compactness), 0.0, 1.0))
    return 1.0, confidence


def _compose_pose_and_gripper(
    cartesian: np.ndarray,
    gripper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    cartesian = np.asarray(cartesian, dtype=np.float32)
    gripper = np.asarray(gripper, dtype=np.float32).reshape(-1)

    num_frames = cartesian.shape[0]
    pose = np.zeros((num_frames, 6), dtype=np.float32)
    pose_dim = min(cartesian.shape[1], 6)
    pose[:, :pose_dim] = cartesian[:, :pose_dim]

    action = np.concatenate([pose, gripper[:, None]], axis=1)
    mask = np.zeros((num_frames, 7), dtype=bool)
    mask[:, :pose_dim] = True
    mask[:, 6] = True
    return action, mask


def _compose_lingbot_30d_single_arm(
    cartesian: np.ndarray,
    joints: np.ndarray,
    gripper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    cartesian = np.asarray(cartesian, dtype=np.float32)
    joints = np.asarray(joints, dtype=np.float32)
    gripper = np.asarray(gripper, dtype=np.float32).reshape(-1)

    num_frames = cartesian.shape[0]
    out = np.zeros((num_frames, 30), dtype=np.float32)
    mask = np.zeros((num_frames, 30), dtype=bool)

    pose_dim = min(cartesian.shape[1], 6)
    joint_dim = min(joints.shape[1], 7) if joints.ndim == 2 else 0

    out[:, :pose_dim] = cartesian[:, :pose_dim]
    mask[:, :pose_dim] = True

    if joint_dim > 0:
        out[:, 14 : 14 + joint_dim] = joints[:, :joint_dim]
        mask[:, 14 : 14 + joint_dim] = True

    out[:, 28] = gripper
    mask[:, 28] = True
    return out, mask


def map_droid_single_arm_actions(
    cartesian: np.ndarray,
    joints: np.ndarray,
    gripper: np.ndarray,
    arm: str = "left",
) -> tuple[np.ndarray, np.ndarray]:
    if arm not in {"left", "right"}:
        raise ValueError(f"Unsupported arm: {arm}")
    return _compose_lingbot_30d_single_arm(cartesian, joints, gripper)


def map_droid_single_arm_state(
    cartesian: np.ndarray,
    joints: np.ndarray,
    gripper: np.ndarray,
    arm: str = "left",
) -> np.ndarray:
    state, _ = map_droid_single_arm_actions(cartesian, joints, gripper, arm=arm)
    return state
