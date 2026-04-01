from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from wan_va.scripts.attach_object_condition_to_latents import (
    attach_object_condition_to_latents,
)


def _write_object_meta(dataset_root: Path) -> None:
    meta_dir = dataset_root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "episode_index": 0,
        "source_episode_id": 5000,
        "object_view": "exterior_2_left",
        "visibility": [1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
        "confidence": [0.9, 0.1, 0.8, 0.7, 0.2, 0.6],
    }
    (meta_dir / "object_condition.jsonl").write_text(
        json.dumps(record) + "\n", encoding="utf-8"
    )


def _write_object_latent(
    dataset_root: Path,
    frame_ids: list[int],
    *,
    start_frame: int = 0,
    end_frame: int = 6,
) -> Path:
    latent_dir = (
        dataset_root
        / "latents"
        / "chunk-000"
        / "observation.images.object_rgb_high"
    )
    latent_dir.mkdir(parents=True, exist_ok=True)
    path = latent_dir / f"episode_000000_{start_frame}_{end_frame}.pth"
    torch.save(
        {
            "latent": torch.zeros((len(frame_ids), 4), dtype=torch.bfloat16),
            "latent_num_frames": len(frame_ids),
            "latent_height": 1,
            "latent_width": 1,
            "frame_ids": frame_ids,
        },
        path,
    )
    return path


def test_attach_object_condition_writes_visibility_and_confidence(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_object_meta(dataset_root)
    latent_path = _write_object_latent(dataset_root, [0, 2, 5])

    updated = attach_object_condition_to_latents(dataset_root)

    assert updated == [latent_path]
    payload = torch.load(latent_path, weights_only=False)
    assert payload["start_frame"] == 0
    assert payload["end_frame"] == 6
    assert torch.equal(payload["visibility"], torch.tensor([1.0, 1.0, 1.0]))
    assert torch.equal(payload["confidence"], torch.tensor([0.9, 0.8, 0.6]))


def test_attach_object_condition_rejects_out_of_range_frame_ids(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_object_meta(dataset_root)
    _write_object_latent(dataset_root, [0, 7])

    with pytest.raises(ValueError, match="frame_ids"):
        attach_object_condition_to_latents(dataset_root)


def test_attach_object_condition_prefers_source_frame_ids(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_object_meta(dataset_root)
    latent_path = _write_object_latent(dataset_root, [0, 1, 2])
    payload = torch.load(latent_path, weights_only=False)
    payload["source_frame_ids"] = [0, 2, 5]
    torch.save(payload, latent_path)

    attach_object_condition_to_latents(dataset_root)

    payload = torch.load(latent_path, weights_only=False)
    assert torch.equal(payload["visibility"], torch.tensor([1.0, 1.0, 1.0]))
    assert torch.equal(payload["confidence"], torch.tensor([0.9, 0.8, 0.6]))
