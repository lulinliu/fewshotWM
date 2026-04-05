from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from wan_va.dataset.droid_object_utils import (
    build_segmented_object_rgb,
    collect_mask_backed_episode_records,
    compute_object_visibility_confidence,
    map_droid_single_arm_actions,
)
from wan_va.scripts.convert_droid_tacc_to_lerobot import (
    _select_episode_records_for_shard,
)


def _write_annotation(root: Path, split: str, episode_id: int) -> Path:
    annotation_dir = root / "annotation" / split
    annotation_dir.mkdir(parents=True, exist_ok=True)
    video_dir = root / "videos" / split / str(episode_id)
    video_dir.mkdir(parents=True, exist_ok=True)
    for index in range(3):
        (video_dir / f"{index}.mp4").write_bytes(b"fake")

    payload = {
        "texts": ["pick the red cup"],
        "episode_id": episode_id,
        "success": 1,
        "video_length": 4,
        "state_length": 4,
        "raw_length": 12,
        "videos": [
            {"video_path": f"videos/{split}/{episode_id}/0.mp4"},
            {"video_path": f"videos/{split}/{episode_id}/1.mp4"},
            {"video_path": f"videos/{split}/{episode_id}/2.mp4"},
        ],
        "action.cartesian_position": [[1, 2, 3, 4, 5, 6, 7]] * 4,
        "action.joint_position": [[10, 11, 12, 13, 14, 15, 16]] * 4,
        "action.gripper_position": [[0.25]] * 4,
    }
    annotation_path = annotation_dir / f"{episode_id}.json"
    annotation_path.write_text(json.dumps(payload), encoding="utf-8")
    return annotation_path


def _write_mask_dir(outputs_root: Path, run_name: str, episode_id: int, view_name: str) -> Path:
    object_dir = outputs_root / run_name / "masks" / str(episode_id) / view_name / "object"
    object_dir.mkdir(parents=True, exist_ok=True)
    for frame_id in range(4):
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[1:3, 1:3] = 255
        Image.fromarray(mask).save(object_dir / f"frame_{frame_id:04d}.png")
    return object_dir


def test_selects_only_mask_backed_episodes(tmp_path: Path) -> None:
    data_root = tmp_path / "droid_tacc"
    outputs_root = tmp_path / "outputs"
    _write_annotation(data_root, "train", 5000)
    _write_annotation(data_root, "train", 5001)
    _write_mask_dir(outputs_root, "subset_masks", 5000, "exterior_2_left")

    records = collect_mask_backed_episode_records(data_root=data_root, outputs_root=outputs_root)

    assert [record["episode_id"] for record in records] == [5000]
    assert records[0]["cam_high_view"] == "exterior_2_left"


def test_skips_episodes_with_incomplete_mask_frames(tmp_path: Path) -> None:
    data_root = tmp_path / "droid_tacc"
    outputs_root = tmp_path / "outputs"
    _write_annotation(data_root, "train", 5000)
    _write_annotation(data_root, "train", 5001)
    incomplete_dir = _write_mask_dir(outputs_root, "subset_masks", 5000, "exterior_1_left")
    _write_mask_dir(outputs_root, "subset_masks", 5001, "exterior_2_left")
    (incomplete_dir / "frame_0003.png").unlink()

    records = collect_mask_backed_episode_records(data_root=data_root, outputs_root=outputs_root)

    assert [record["episode_id"] for record in records] == [5001]


def test_maps_selected_exterior_to_cam_high_and_wrist_to_cam_wrist(tmp_path: Path) -> None:
    data_root = tmp_path / "droid_tacc"
    outputs_root = tmp_path / "outputs"
    _write_annotation(data_root, "val", 7000)
    _write_mask_dir(outputs_root, "subset_masks", 7000, "exterior_1_left")

    record = collect_mask_backed_episode_records(data_root=data_root, outputs_root=outputs_root)[0]

    assert record["cam_high_path"] == data_root / "videos" / "val" / "7000" / "0.mp4"
    assert record["cam_wrist_path"] == data_root / "videos" / "val" / "7000" / "2.mp4"


def test_builds_segmented_object_rgb_and_visibility_confidence() -> None:
    rgb = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[1:3, 1:3] = 255

    segmented = build_segmented_object_rgb(rgb, mask)
    visibility, confidence = compute_object_visibility_confidence(mask)

    assert segmented.shape == rgb.shape
    assert np.all(segmented[mask == 0] == 0)
    assert np.array_equal(segmented[1:3, 1:3], rgb[1:3, 1:3])
    assert visibility == 1.0
    assert 0.0 < confidence <= 1.0


def test_maps_single_arm_droid_actions_into_30d_lingbot_layout() -> None:
    cartesian = np.array([[1, 2, 3, 4, 5, 6, 7]], dtype=np.float32)
    joints = np.array([[10, 11, 12, 13, 14, 15, 16]], dtype=np.float32)
    gripper = np.array([[0.25]], dtype=np.float32)

    action, mask = map_droid_single_arm_actions(cartesian, joints, gripper, arm="left")

    assert action.shape == (1, 30)
    assert mask.shape == (1, 30)
    np.testing.assert_array_equal(action[0, :6], cartesian[0, :6])
    np.testing.assert_array_equal(action[0, 14:21], joints[0, :7])
    assert action[0, 28] == gripper[0, 0]
    np.testing.assert_array_equal(
        np.flatnonzero(mask[0]),
        np.array([0, 1, 2, 3, 4, 5, 14, 15, 16, 17, 18, 19, 20, 28]),
    )
    assert np.count_nonzero(action[0]) == 14


def test_select_episode_records_for_shard_uses_strided_partition() -> None:
    records = [{"episode_id": idx} for idx in range(10)]

    shard_records = _select_episode_records_for_shard(
        records,
        shard_rank=2,
        shard_count=4,
    )

    assert [record["episode_id"] for record in shard_records] == [2, 6]
