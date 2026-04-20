from __future__ import annotations

import json
from pathlib import Path

import torch

from wan_va.scripts.extract_lerobot_latents import (
    _build_latent_payload,
    _build_object_frame_metadata,
    _iter_segment_jobs,
    _select_segment_jobs,
    _segment_output_path,
)


def _write_episodes(dataset_root: Path) -> None:
    meta_dir = dataset_root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    records = [
        {
            "episode_index": 0,
            "tasks": ["pick cube"],
            "length": 12,
            "action_config": [
                {"start_frame": 0, "end_frame": 12, "action_text": "pick cube"}
            ],
        },
        {
            "episode_index": 1,
            "tasks": ["place cube"],
            "length": 20,
            "action_config": [
                {"start_frame": 0, "end_frame": 8, "action_text": "reach"},
                {"start_frame": 8, "end_frame": 20, "action_text": "place"},
            ],
        },
    ]
    with (meta_dir / "episodes.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def test_iter_segment_jobs_reads_action_config(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_episodes(dataset_root)

    jobs = _iter_segment_jobs(dataset_root)

    assert jobs == [
        {
            "episode_index": 0,
            "chunk_id": 0,
            "start_frame": 0,
            "end_frame": 12,
            "text": "pick cube",
        },
        {
            "episode_index": 1,
            "chunk_id": 0,
            "start_frame": 0,
            "end_frame": 8,
            "text": "reach",
        },
        {
            "episode_index": 1,
            "chunk_id": 0,
            "start_frame": 8,
            "end_frame": 20,
            "text": "place",
        },
    ]


def test_select_segment_jobs_shards_by_episode_index() -> None:
    jobs = [
        {"episode_index": 0},
        {"episode_index": 1},
        {"episode_index": 2},
        {"episode_index": 3},
    ]

    selected = _select_segment_jobs(jobs, shard_rank=1, shard_count=2, max_segments=1)

    assert selected == [{"episode_index": 1}]


def test_segment_output_path_uses_expected_filename(tmp_path: Path) -> None:
    path = _segment_output_path(
        dataset_root=tmp_path,
        chunk_id=3,
        video_key="observation.images.object_rgb_high",
        episode_index=7,
        start_frame=8,
        end_frame=20,
    )

    assert path == (
        tmp_path
        / "latents"
        / "chunk-003"
        / "observation.images.object_rgb_high"
        / "episode_000007_8_20.pth"
    )


def test_build_latent_payload_keeps_shapes_and_metadata() -> None:
    mu = torch.arange(2 * 3 * 2 * 1, dtype=torch.float32).reshape(1, 3, 2, 2, 1)
    text_emb = torch.zeros((4, 8), dtype=torch.bfloat16)

    payload = _build_latent_payload(
        normalized_mu=mu,
        video_num_frames=10,
        video_height=192,
        video_width=320,
        text_emb=text_emb,
        text="pick cube",
        frame_ids=[2, 3, 4, 5],
        start_frame=2,
        end_frame=6,
        fps=5,
        ori_fps=5,
    )

    assert payload["latent"].shape == (4, 3)
    assert payload["latent_num_frames"] == 2
    assert payload["latent_height"] == 2
    assert payload["latent_width"] == 1
    assert payload["video_num_frames"] == 10
    assert payload["text"] == "pick cube"
    assert payload["frame_ids"] == [2, 3, 4, 5]


def test_build_object_frame_metadata_aligns_latent_and_source_frames() -> None:
    frame_ids, source_frame_ids = _build_object_frame_metadata(
        start_frame=10,
        latent_num_frames=4,
    )

    assert frame_ids == [0, 1, 2, 3]
    assert source_frame_ids == [10, 11, 15, 19]
