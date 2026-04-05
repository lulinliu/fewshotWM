from __future__ import annotations

import csv
import json
from pathlib import Path

import av
import numpy as np
import torch


def _write_mp4(path: Path, frames: list[np.ndarray], fps: int = 5) -> None:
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


def _make_episode_files(root: Path, shard: str, episode_index: int, length: int, value: int) -> None:
    shard_root = root / shard
    videos = shard_root / "videos" / "chunk-000"
    latents = shard_root / "latents" / "chunk-000"
    data = shard_root / "data" / "chunk-000"
    meta = shard_root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)

    frames = [np.full((4, 4, 3), fill_value=value, dtype=np.uint8) for _ in range(length)]
    for key in [
        "observation.images.cam_high",
        "observation.images.cam_wrist",
        "observation.images.object_rgb_high",
        "observation.images.arm_rgb_high",
    ]:
        _write_mp4(videos / key / f"episode_{episode_index:06d}.mp4", frames)

    latent_payload = {"token": value}
    for key in [
        "observation.images.cam_high",
        "observation.images.cam_wrist",
        "observation.images.object_rgb_high",
    ]:
        out = latents / key / f"episode_{episode_index:06d}_0_{length}.pth"
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(latent_payload, out)

    (data / f"episode_{episode_index:06d}.parquet").write_bytes(b"fake-parquet")


def _build_fixture(tmp_path: Path) -> tuple[Path, Path]:
    sample_root = tmp_path / "sample64"
    propose_root = tmp_path / "propose"
    sample_root.mkdir(parents=True, exist_ok=True)
    propose_root.mkdir(parents=True, exist_ok=True)

    sampled_rows = [
        {
            "shard": "shard-000",
            "source_episode_index": "10",
            "subset_episode_index": "0",
            "length": "40",
            "object_view": "exterior_1_left",
            "tasks": "move red cup",
        },
        {
            "shard": "shard-000",
            "source_episode_index": "11",
            "subset_episode_index": "1",
            "length": "44",
            "object_view": "exterior_1_left",
            "tasks": "move blue bowl",
        },
        {
            "shard": "shard-001",
            "source_episode_index": "20",
            "subset_episode_index": "0",
            "length": "38",
            "object_view": "exterior_2_left",
            "tasks": "move green spoon",
        },
        {
            "shard": "shard-001",
            "source_episode_index": "21",
            "subset_episode_index": "1",
            "length": "42",
            "object_view": "exterior_2_left",
            "tasks": "move yellow tape",
        },
    ]
    with (sample_root / "sampled_episodes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "shard",
                "source_episode_index",
                "subset_episode_index",
                "length",
                "object_view",
                "tasks",
            ],
        )
        writer.writeheader()
        writer.writerows(sampled_rows)

    (sample_root / "subset_summary.json").write_text(
        json.dumps({"source_root": "fake", "subset_root": str(sample_root)}),
        encoding="utf-8",
    )

    shard0 = sample_root / "shard-000" / "meta"
    shard1 = sample_root / "shard-001" / "meta"
    shard0.mkdir(parents=True, exist_ok=True)
    shard1.mkdir(parents=True, exist_ok=True)

    info = {
        "features": {
            "observation.images.cam_high": {"dtype": "video", "shape": [3, 4, 4]},
            "observation.images.cam_wrist": {"dtype": "video", "shape": [3, 4, 4]},
            "observation.images.object_rgb_high": {"dtype": "video", "shape": [3, 4, 4]},
            "observation.images.arm_rgb_high": {"dtype": "video", "shape": [3, 4, 4]},
        }
    }
    for meta_dir in [shard0, shard1]:
        (meta_dir / "info.json").write_text(json.dumps(info), encoding="utf-8")

    (shard0 / "episodes.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "episode_index": 0,
                        "tasks": ["move red cup"],
                        "length": 40,
                        "action_config": [{"start_frame": 0, "end_frame": 40, "action_text": "move red cup"}],
                        "object_view": "exterior_1_left",
                    }
                ),
                json.dumps(
                    {
                        "episode_index": 1,
                        "tasks": ["move blue bowl"],
                        "length": 44,
                        "action_config": [{"start_frame": 0, "end_frame": 44, "action_text": "move blue bowl"}],
                        "object_view": "exterior_1_left",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (shard1 / "episodes.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "episode_index": 0,
                        "tasks": ["move green spoon"],
                        "length": 38,
                        "action_config": [{"start_frame": 0, "end_frame": 38, "action_text": "move green spoon"}],
                        "object_view": "exterior_2_left",
                    }
                ),
                json.dumps(
                    {
                        "episode_index": 1,
                        "tasks": ["move yellow tape"],
                        "length": 42,
                        "action_config": [{"start_frame": 0, "end_frame": 42, "action_text": "move yellow tape"}],
                        "object_view": "exterior_2_left",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (shard0 / "object_condition.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "episode_index": 0,
                        "source_episode_id": 10,
                        "object_view": "exterior_1_left",
                        "visibility": [1.0] * 40,
                        "confidence": [0.5] * 40,
                    }
                ),
                json.dumps(
                    {
                        "episode_index": 1,
                        "source_episode_id": 11,
                        "object_view": "exterior_1_left",
                        "visibility": [1.0] * 44,
                        "confidence": [0.6] * 44,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (shard1 / "object_condition.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "episode_index": 0,
                        "source_episode_id": 20,
                        "object_view": "exterior_2_left",
                        "visibility": [1.0] * 38,
                        "confidence": [0.7] * 38,
                    }
                ),
                json.dumps(
                    {
                        "episode_index": 1,
                        "source_episode_id": 21,
                        "object_view": "exterior_2_left",
                        "visibility": [1.0] * 42,
                        "confidence": [0.8] * 42,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    _make_episode_files(sample_root, "shard-000", 0, 40, value=10)
    _make_episode_files(sample_root, "shard-000", 1, 44, value=20)
    _make_episode_files(sample_root, "shard-001", 0, 38, value=30)
    _make_episode_files(sample_root, "shard-001", 1, 42, value=40)

    results = [
        {"episode": "10", "instruction": "move red cup", "proposal": {"manipulated_target": "red cup", "sam_target": "cup"}},
        {"episode": "11", "instruction": "move blue bowl", "proposal": {"manipulated_target": "blue bowl", "sam_target": "bowl"}},
        {"episode": "20", "instruction": "move green spoon", "proposal": {"manipulated_target": "green spoon", "sam_target": "spoon"}},
        {"episode": "21", "instruction": "move yellow tape", "proposal": {"manipulated_target": "yellow tape", "sam_target": "tape"}},
    ]
    (propose_root / "results.rank0.jsonl").write_text(
        "\n".join(json.dumps(row) for row in results) + "\n",
        encoding="utf-8",
    )
    return sample_root, propose_root


def test_build_manifest(tmp_path: Path) -> None:
    from wan_va.scripts.build_objectswap_sample64 import build_manifest

    sample_root, propose_root = _build_fixture(tmp_path)

    manifest = build_manifest(sample_root=sample_root, propose_root=propose_root)

    assert len(manifest) == 4
    assert manifest[0]["shard"] == "shard-000"
    assert manifest[0]["episode_index"] == 0
    assert manifest[0]["source_episode_id"] == 10
    assert manifest[0]["object_view"] == "exterior_1_left"
    assert manifest[0]["task"] == "move red cup"
    assert manifest[0]["manipulated_target"] == "red cup"
    assert manifest[0]["sam_target"] == "cup"


def test_build_near_and_far_pairs_are_derangements(tmp_path: Path) -> None:
    from wan_va.scripts.build_objectswap_sample64 import build_manifest, build_swap_pairs

    sample_root, propose_root = _build_fixture(tmp_path)
    manifest = build_manifest(sample_root=sample_root, propose_root=propose_root)

    near_pairs = build_swap_pairs(manifest, mode="near")
    far_pairs = build_swap_pairs(manifest, mode="far")

    assert len(near_pairs) == 4
    assert len(far_pairs) == 4
    assert {row["target_key"] for row in near_pairs} == {row["target_key"] for row in far_pairs}
    assert {row["donor_key"] for row in near_pairs} == {row["target_key"] for row in near_pairs}
    assert {row["donor_key"] for row in far_pairs} == {row["target_key"] for row in far_pairs}
    for row in near_pairs + far_pairs:
        assert row["target_key"] != row["donor_key"]
        assert row["target_object_view"] == row["donor_object_view"]
        assert row["target_manipulated_target"] != row["donor_manipulated_target"]


def test_materialize_swapped_root_rewrites_only_object_and_text(tmp_path: Path) -> None:
    from wan_va.scripts.build_objectswap_sample64 import (
        build_manifest,
        build_swap_pairs,
        materialize_swapped_root,
    )

    sample_root, propose_root = _build_fixture(tmp_path)
    manifest = build_manifest(sample_root=sample_root, propose_root=propose_root)
    near_pairs = build_swap_pairs(manifest, mode="near")
    out_root = tmp_path / "sample64_swap_near"

    materialize_swapped_root(
        sample_root=sample_root,
        output_root=out_root,
        pair_rows=near_pairs,
        mode="near",
    )

    pair_map = {row["target_key"]: row for row in near_pairs}
    target_key = "shard-000:0"
    donor_row = pair_map[target_key]

    donor_object_video = sample_root / donor_row["donor_object_video_relpath"]
    target_object_video = out_root / "shard-000" / "videos" / "chunk-000" / "observation.images.object_rgb_high" / "episode_000000.mp4"
    assert target_object_video.read_bytes() == donor_object_video.read_bytes()

    donor_latent = sample_root / donor_row["donor_object_latent_relpath"]
    target_latent = out_root / "shard-000" / "latents" / "chunk-000" / "observation.images.object_rgb_high" / "episode_000000_0_40.pth"
    assert torch.load(target_latent)["token"] == torch.load(donor_latent)["token"]

    cam_high_path = out_root / "shard-000" / "videos" / "chunk-000" / "observation.images.cam_high" / "episode_000000.mp4"
    assert cam_high_path.read_bytes() == (sample_root / "shard-000" / "videos" / "chunk-000" / "observation.images.cam_high" / "episode_000000.mp4").read_bytes()

    with (out_root / "shard-000" / "meta" / "episodes.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert rows[0]["tasks"][0] == donor_row["donor_task"]
    assert rows[0]["length"] == 40
    assert rows[0]["action_config"][0]["action_text"] == donor_row["donor_task"]

    with (out_root / "shard-000" / "meta" / "object_condition.jsonl").open(encoding="utf-8") as f:
        object_rows = [json.loads(line) for line in f if line.strip()]
    assert object_rows[0]["episode_index"] == 0
    assert object_rows[0]["source_episode_id"] == donor_row["donor_source_episode_id"]
    assert object_rows[0]["object_view"] == donor_row["donor_object_view"]

    swap_manifest = out_root / "swap_manifest.csv"
    swap_summary = out_root / "swap_summary.json"
    assert swap_manifest.is_file()
    assert swap_summary.is_file()
