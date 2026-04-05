from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

from wan_va.dataset.lerobot_latent_dataset import LatentLeRobotDataset


class _FakeMeta:
    def get_episode_chunk(self, episode_index: int) -> int:
        return 0


def _write_latent_file(
    base_dir: Path,
    key: str,
    episode_index: int,
    start_frame: int,
    end_frame: int,
    *,
    include_object_meta: bool = False,
) -> None:
    target_dir = base_dir / "chunk-000" / key
    target_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "latent": torch.zeros((4 * 2 * 3, 5), dtype=torch.bfloat16),
        "latent_num_frames": 4,
        "latent_height": 2,
        "latent_width": 3,
        "frame_ids": [0, 1, 2, 3],
    }
    if include_object_meta:
        payload["visibility"] = torch.tensor([1.0, 1.0, 0.0, 1.0], dtype=torch.float32)
        payload["confidence"] = torch.tensor([0.9, 0.7, 0.1, 0.8], dtype=torch.float32)
    torch.save(
        payload,
        target_dir / f"episode_{episode_index:06d}_{start_frame}_{end_frame}.pth",
    )


def _build_dataset_stub(tmp_path: Path) -> LatentLeRobotDataset:
    dataset = LatentLeRobotDataset.__new__(LatentLeRobotDataset)
    dataset.latent_path = tmp_path / "latents"
    dataset.meta = _FakeMeta()
    dataset.used_video_keys = [
        "observation.images.cam_high",
        "observation.images.cam_wrist",
    ]
    dataset.object_video_key = "observation.images.object_rgb_high"
    dataset.arm_video_key = "observation.images.arm_rgb_high"
    dataset.config = SimpleNamespace(
        object_video_key=dataset.object_video_key,
        arm_video_key=dataset.arm_video_key,
        env_type="none",
    )
    return dataset


def test_check_meta_requires_arm_latent_file_when_arm_enabled(tmp_path: Path) -> None:
    dataset = _build_dataset_stub(tmp_path)
    for key in dataset.used_video_keys:
        _write_latent_file(dataset.latent_path, key, episode_index=0, start_frame=0, end_frame=4)
    _write_latent_file(
        dataset.latent_path,
        dataset.object_video_key,
        episode_index=0,
        start_frame=0,
        end_frame=4,
        include_object_meta=True,
    )

    assert dataset._check_meta(0, 4, 0) is False

    _write_latent_file(
        dataset.latent_path,
        dataset.arm_video_key,
        episode_index=0,
        start_frame=0,
        end_frame=4,
    )
    assert dataset._check_meta(0, 4, 0) is True


def test_build_arm_condition_dict_only_contains_latents_and_frame_ids(tmp_path: Path) -> None:
    dataset = _build_dataset_stub(tmp_path)
    arm_data = {
        "latent": torch.arange(4 * 2 * 3 * 5, dtype=torch.float32).reshape(24, 5),
        "latent_num_frames": 4,
        "latent_height": 2,
        "latent_width": 3,
        "frame_ids": [0, 1, 2, 3],
    }

    out = dataset._build_arm_condition_dict(arm_data)

    assert set(out.keys()) == {"latents", "frame_ids"}
    assert tuple(out["latents"].shape) == (5, 4, 2, 3)
    assert out["frame_ids"] == [0, 1, 2, 3]

