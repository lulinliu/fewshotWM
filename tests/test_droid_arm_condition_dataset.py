from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np

from wan_va.configs import VA_CONFIGS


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


def test_arm_configs_are_registered() -> None:
    assert "droid_arm" in VA_CONFIGS
    assert "droid_arm_train" in VA_CONFIGS
    assert "droid_arm_i2av" in VA_CONFIGS
    assert VA_CONFIGS["droid_arm"].arm_video_key == "observation.images.arm_rgb_high"


def test_render_masked_frames_from_cam_high(tmp_path: Path) -> None:
    from wan_va.scripts.augment_lerobot_with_arm_stream import render_masked_frames

    frames = [
        np.full((4, 4, 3), fill_value=50, dtype=np.uint8),
        np.full((4, 4, 3), fill_value=90, dtype=np.uint8),
    ]
    masks = [
        np.array(
            [
                [0, 0, 0, 0],
                [0, 255, 255, 0],
                [0, 255, 255, 0],
                [0, 0, 0, 0],
            ],
            dtype=np.uint8,
        ),
        np.array(
            [
                [255, 0, 0, 255],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [255, 0, 0, 255],
            ],
            dtype=np.uint8,
        ),
    ]

    rendered = render_masked_frames(frames, masks)

    assert len(rendered) == 2
    assert rendered[0][0, 0].tolist() == [0, 0, 0]
    assert rendered[0][1, 1].tolist() == [50, 50, 50]
    assert rendered[1][0, 0].tolist() == [90, 90, 90]
    assert rendered[1][1, 1].tolist() == [0, 0, 0]


def test_augment_shard_with_arm_stream_updates_metadata_and_writes_video(tmp_path: Path) -> None:
    from wan_va.scripts.augment_lerobot_with_arm_stream import augment_shard_with_arm_stream

    shard_root = tmp_path / "shard-000"
    meta_dir = shard_root / "meta"
    videos_root = shard_root / "videos" / "chunk-000"
    meta_dir.mkdir(parents=True, exist_ok=True)

    info = {
        "features": {
            "observation.images.cam_high": {"dtype": "video", "shape": [3, 4, 4]},
            "observation.images.cam_wrist": {"dtype": "video", "shape": [3, 4, 4]},
            "observation.images.object_rgb_high": {"dtype": "video", "shape": [3, 4, 4]},
        }
    }
    (meta_dir / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (meta_dir / "object_condition.jsonl").write_text(
        json.dumps({"episode_index": 3, "source_episode_id": 5003, "object_view": "exterior_1_left"}) + "\n",
        encoding="utf-8",
    )

    cam_high_frames = [
        np.full((4, 4, 3), fill_value=10, dtype=np.uint8),
        np.full((4, 4, 3), fill_value=20, dtype=np.uint8),
    ]
    _write_mp4(
        videos_root / "observation.images.cam_high" / "episode_000003.mp4",
        cam_high_frames,
    )
    _write_mp4(
        videos_root / "observation.images.cam_wrist" / "episode_000003.mp4",
        cam_high_frames,
    )
    _write_mp4(
        videos_root / "observation.images.object_rgb_high" / "episode_000003.mp4",
        cam_high_frames,
    )

    mask_dir = tmp_path / "propose" / "masks" / "5003" / "exterior_1_left" / "arm"
    mask_dir.mkdir(parents=True, exist_ok=True)
    for idx, value in enumerate((255, 0)):
        frame = np.zeros((4, 4), dtype=np.uint8)
        frame[1:3, 1:3] = value
        av_frame = av.VideoFrame.from_ndarray(frame, format="gray")
        Image_path = mask_dir / f"{idx:06d}.png"
        av_frame.to_image().save(Image_path)

    augment_shard_with_arm_stream(
        shard_root=shard_root,
        propose_root=tmp_path / "propose",
    )

    arm_video = videos_root / "observation.images.arm_rgb_high" / "episode_000003.mp4"
    assert arm_video.is_file()
    updated_info = json.loads((meta_dir / "info.json").read_text(encoding="utf-8"))
    assert "observation.images.arm_rgb_high" in updated_info["features"]


def test_extract_supports_arm_video_key() -> None:
    from wan_va.scripts import extract_lerobot_latents as extract_module

    assert hasattr(extract_module, "_segment_output_path")
    arm_cfg = VA_CONFIGS["droid_arm"]
    assert arm_cfg.arm_video_key == "observation.images.arm_rgb_high"

