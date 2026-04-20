from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from wan_va.dataset import lerobot_latent_dataset as dataset_module
from wan_va.dataset.lerobot_latent_dataset import LatentLeRobotDataset
from wan_va.configs import VA_CONFIGS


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
    dataset.config = SimpleNamespace(object_video_key=dataset.object_video_key)
    return dataset


def test_check_meta_requires_object_latent_file(tmp_path: Path) -> None:
    dataset = _build_dataset_stub(tmp_path)
    for key in dataset.used_video_keys:
        _write_latent_file(dataset.latent_path, key, episode_index=0, start_frame=0, end_frame=4)

    assert dataset._check_meta(0, 4, 0) is False

    _write_latent_file(
        dataset.latent_path,
        dataset.object_video_key,
        episode_index=0,
        start_frame=0,
        end_frame=4,
        include_object_meta=True,
    )
    assert dataset._check_meta(0, 4, 0) is True


def test_get_range_object_latent_data_loads_visibility_and_confidence(tmp_path: Path) -> None:
    dataset = _build_dataset_stub(tmp_path)
    _write_latent_file(
        dataset.latent_path,
        dataset.object_video_key,
        episode_index=3,
        start_frame=10,
        end_frame=14,
        include_object_meta=True,
    )

    object_data = dataset._get_range_object_latent_data(10, 14, 3)

    assert object_data["latent_num_frames"] == 4
    assert object_data["latent_height"] == 2
    assert object_data["latent_width"] == 3
    assert object_data["frame_ids"] == [0, 1, 2, 3]
    assert torch.equal(
        object_data["visibility"], torch.tensor([1.0, 1.0, 0.0, 1.0], dtype=torch.float32)
    )
    assert torch.equal(
        object_data["confidence"], torch.tensor([0.9, 0.7, 0.1, 0.8], dtype=torch.float32)
    )


def test_build_object_condition_dict_returns_expected_shapes(tmp_path: Path) -> None:
    dataset = _build_dataset_stub(tmp_path)
    object_data = {
        "latent": torch.arange(4 * 2 * 3 * 5, dtype=torch.float32).reshape(24, 5),
        "latent_num_frames": 4,
        "latent_height": 2,
        "latent_width": 3,
        "frame_ids": [0, 1, 2, 3],
        "visibility": torch.tensor([1.0, 0.0, 1.0, 1.0], dtype=torch.float32),
        "confidence": torch.tensor([0.8, 0.2, 0.7, 0.9], dtype=torch.float32),
    }

    out = dataset._build_object_condition_dict(object_data)

    assert tuple(out["latents"].shape) == (5, 4, 2, 3)
    assert tuple(out["visibility"].shape) == (4,)
    assert tuple(out["confidence"].shape) == (4,)
    assert out["frame_ids"] == [0, 1, 2, 3]


def test_construct_lerobot_multi_processor_skips_pool_for_single_worker(
    tmp_path: Path, monkeypatch
) -> None:
    repo_root = tmp_path / "repo_a" / "meta"
    repo_root.mkdir(parents=True, exist_ok=True)
    (repo_root / "info.json").write_text("{}", encoding="utf-8")
    config = SimpleNamespace(dataset_path=str(tmp_path))

    monkeypatch.setattr(
        dataset_module,
        "construct_lerobot",
        lambda repo_id, config: repo_id,
    )

    def _fail_pool(*args, **kwargs):
        raise AssertionError("Pool should not be used for a single init worker")

    monkeypatch.setattr(dataset_module, "Pool", _fail_pool)

    datasets = dataset_module.construct_lerobot_multi_processor(
        config=config,
        num_init_worker=1,
    )

    assert datasets == [str(tmp_path / "repo_a")]


def test_action_post_process_outputs_direct_7d_droid_actions() -> None:
    dataset = LatentLeRobotDataset.__new__(LatentLeRobotDataset)
    dataset.config = deepcopy(VA_CONFIGS["droid_train"])
    dataset.q01 = np.asarray(dataset.config.norm_stat["q01"], dtype=np.float32)
    dataset.q99 = np.asarray(dataset.config.norm_stat["q99"], dtype=np.float32)

    action = np.zeros((4, dataset.config.action_dim), dtype=np.float32)
    action[:, :6] = np.arange(6, dtype=np.float32)
    action[:, 6] = 0.25
    latent_frame_ids = [0, 1, 2, 3, 4]

    actions, actions_mask = dataset._action_post_process(
        local_start_frame=0,
        local_end_frame=4,
        latent_frame_ids=latent_frame_ids,
        action=action,
    )

    assert tuple(actions.shape) == (7, 2, 4, 1)
    assert tuple(actions_mask.shape) == (7, 2, 4, 1)
    assert torch.all(actions_mask)
