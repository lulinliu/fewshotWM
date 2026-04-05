from __future__ import annotations

import json
from pathlib import Path


VIDEO_KEYS = [
    "observation.images.cam_high",
    "observation.images.cam_wrist",
    "observation.images.object_rgb_high",
]


def _write_fixture(root: Path) -> Path:
    shard = root / "shard-000"
    for sub in ["data/chunk-000", "meta"]:
        (shard / sub).mkdir(parents=True, exist_ok=True)
    for key in VIDEO_KEYS:
        (shard / "videos" / "chunk-000" / key).mkdir(parents=True, exist_ok=True)
        (shard / "latents" / "chunk-000" / key).mkdir(parents=True, exist_ok=True)

    info = {
        "chunks_size": 1000,
        "codebase_version": "test",
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": {},
        "fps": 5,
        "robot_type": "testbot",
        "splits": {"train": "0:3"},
        "total_chunks": 1,
        "total_episodes": 3,
        "total_frames": 23,
        "total_tasks": 3,
        "total_videos": 9,
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    }
    (shard / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (shard / "empty_emb.pt").write_bytes(b"emb")

    episodes = [
        {
            "episode_index": 0,
            "tasks": ["too short"],
            "length": 3,
            "action_config": [{"start_frame": 0, "end_frame": 3, "action_text": "too short"}],
            "object_view": "exterior_1_left",
        },
        {
            "episode_index": 1,
            "tasks": ["keep one"],
            "length": 8,
            "action_config": [{"start_frame": 0, "end_frame": 8, "action_text": "keep one"}],
            "object_view": "exterior_2_left",
        },
        {
            "episode_index": 2,
            "tasks": ["keep two"],
            "length": 12,
            "action_config": [{"start_frame": 0, "end_frame": 12, "action_text": "keep two"}],
            "object_view": "exterior_1_left",
        },
    ]
    (shard / "meta" / "episodes.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in episodes),
        encoding="utf-8",
    )
    tasks_rows = [
        {"task_index": 0, "task": "too short"},
        {"task_index": 1, "task": "keep one"},
        {"task_index": 2, "task": "keep two"},
    ]
    (shard / "meta" / "tasks.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in tasks_rows),
        encoding="utf-8",
    )
    object_rows = [
        {
            "episode_index": 0,
            "source_episode_id": 100,
            "object_view": "exterior_1_left",
            "visibility": [1.0] * 3,
            "confidence": [0.1] * 3,
        },
        {
            "episode_index": 1,
            "source_episode_id": 101,
            "object_view": "exterior_2_left",
            "visibility": [1.0] * 8,
            "confidence": [0.2] * 8,
        },
        {
            "episode_index": 2,
            "source_episode_id": 102,
            "object_view": "exterior_1_left",
            "visibility": [1.0] * 12,
            "confidence": [0.3] * 12,
        },
    ]
    (shard / "meta" / "object_condition.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in object_rows),
        encoding="utf-8",
    )
    episode_stats = []
    for idx, task_index in [(0, 0), (1, 1), (2, 2)]:
        episode_stats.append(
            {
                "episode_index": idx,
                "stats": {
                    "episode_index": {
                        "min": [idx],
                        "max": [idx],
                        "mean": [float(idx)],
                        "std": [0.0],
                        "count": [1],
                    },
                    "task_index": {
                        "min": [task_index],
                        "max": [task_index],
                        "mean": [float(task_index)],
                        "std": [0.0],
                        "count": [1],
                    },
                },
            }
        )
    (shard / "meta" / "episodes_stats.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in episode_stats),
        encoding="utf-8",
    )

    for idx, length in [(0, 3), (1, 8), (2, 12)]:
        (shard / "data" / "chunk-000" / f"episode_{idx:06d}.parquet").write_bytes(f"pq{idx}".encode())
        for key in VIDEO_KEYS:
            (shard / "videos" / "chunk-000" / key / f"episode_{idx:06d}.mp4").write_bytes(
                f"mp4-{key}-{idx}".encode()
            )
            (shard / "latents" / "chunk-000" / key / f"episode_{idx:06d}_0_{length}.pth").write_bytes(
                f"pth-{key}-{idx}".encode()
            )
    return root


def test_materialize_clean_dataset_filters_lt8_and_renumbers(tmp_path: Path) -> None:
    from wan_va.scripts.build_clean_lerobot_dataset import materialize_clean_dataset

    source = _write_fixture(tmp_path / "source")
    output = tmp_path / "clean"

    materialize_clean_dataset(source, output, min_length=8)

    shard = output / "shard-000"
    with (shard / "meta" / "episodes.jsonl").open() as f:
        episodes = [json.loads(line) for line in f if line.strip()]
    with (shard / "meta" / "object_condition.jsonl").open() as f:
        object_rows = [json.loads(line) for line in f if line.strip()]
    with (shard / "meta" / "tasks.jsonl").open() as f:
        tasks_rows = [json.loads(line) for line in f if line.strip()]
    with (shard / "meta" / "episodes_stats.jsonl").open() as f:
        stats_rows = [json.loads(line) for line in f if line.strip()]
    info = json.loads((shard / "meta" / "info.json").read_text())
    summary = json.loads((output / "clean_summary.json").read_text())

    assert [row["episode_index"] for row in episodes] == [0, 1]
    assert [row["length"] for row in episodes] == [8, 12]
    assert [row["episode_index"] for row in object_rows] == [0, 1]
    assert [row["source_episode_id"] for row in object_rows] == [101, 102]
    assert [row["task"] for row in tasks_rows] == ["keep one", "keep two"]
    assert [row["episode_index"] for row in stats_rows] == [0, 1]
    assert stats_rows[0]["stats"]["task_index"]["min"] == [0]
    assert stats_rows[1]["stats"]["task_index"]["min"] == [1]
    assert info["total_episodes"] == 2
    assert info["total_frames"] == 20
    assert info["total_videos"] == 6
    assert summary["removed_episodes"] == 1
    assert summary["kept_episodes"] == 2

    assert (shard / "data" / "chunk-000" / "episode_000000.parquet").exists()
    assert (shard / "data" / "chunk-000" / "episode_000001.parquet").exists()
    assert not (shard / "data" / "chunk-000" / "episode_000002.parquet").exists()
    assert (shard / "latents" / "chunk-000" / VIDEO_KEYS[0] / "episode_000000_0_8.pth").exists()
    assert (shard / "latents" / "chunk-000" / VIDEO_KEYS[0] / "episode_000001_0_12.pth").exists()
