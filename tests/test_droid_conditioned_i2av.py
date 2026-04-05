from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from wan_va.configs import VA_CONFIGS
from wan_va.configs.va_droid_cfg import va_droid_cfg
from wan_va.scripts.droid_conditioned_i2av import (
    EpisodeJob,
    build_kv_windows,
    get_gt_state_chunk,
    merge_chunk_predictions,
    project_droid_actions_to_7d,
    run_conditioned_episode,
    shard_episode_jobs,
    slice_object_condition_range,
    slice_object_condition_window,
)
from wan_va.wan_va_server import VA_Server


class _DummyModel:
    def __init__(self) -> None:
        self.frame_st_id = 0
        self.compute_obs = None
        self.compute_calls = []
        self.reset_prompt = None
        self.infer_calls = []

    def _reset(self, prompt=None):
        self.reset_prompt = prompt
        self.frame_st_id = 0

    def _infer(self, obs, frame_st_id=0):
        self.infer_calls.append((obs, frame_st_id))
        action = np.full((7, 4, 16), fill_value=len(self.infer_calls), dtype=np.float32)
        latents = torch.full((1, 48, 4, 12, 40), fill_value=float(len(self.infer_calls)), dtype=torch.float32)
        return action, latents

    def _compute_kv_cache(self, obs):
        self.compute_obs = obs
        self.compute_calls.append(obs)
        latent_frames = int(np.ceil(len(obs["obs"]) / 4))
        if self.frame_st_id == 0:
            latent_frames += 1
        self.frame_st_id += latent_frames

    def decode_one_video(self, latents, output_type):
        assert output_type == "np"
        assert tuple(latents.shape) == (1, 48, 10, 12, 40)
        return [np.zeros((10, 16, 16, 3), dtype=np.uint8)]


def test_droid_i2av_config_is_registered() -> None:
    assert "droid_i2av" in VA_CONFIGS


def test_droid_base_config_uses_training_action_grid() -> None:
    assert va_droid_cfg.action_per_frame == 4


def test_slice_object_condition_window_uses_frame_window_after_first_obs() -> None:
    visibility, confidence = slice_object_condition_window(
        {
            "visibility": [0.9, 0.8, 0.7, 0.6, 0.5],
            "confidence": [0.4, 0.3, 0.2, 0.1, 0.0],
        },
        kv_end=5,
    )

    assert np.allclose(visibility, np.asarray([0.8, 0.7, 0.6, 0.5], dtype=np.float32))
    assert np.allclose(confidence, np.asarray([0.3, 0.2, 0.1, 0.0], dtype=np.float32))


def test_slice_object_condition_range_keeps_requested_raw_frames() -> None:
    visibility, confidence = slice_object_condition_range(
        {
            "visibility": [0.9, 0.8, 0.7, 0.6, 0.5],
            "confidence": [0.4, 0.3, 0.2, 0.1, 0.0],
        },
        start=2,
        end=5,
    )

    assert np.allclose(visibility, np.asarray([0.7, 0.6, 0.5], dtype=np.float32))
    assert np.allclose(confidence, np.asarray([0.2, 0.1, 0.0], dtype=np.float32))


def test_build_kv_windows_covers_episode_after_first_frame() -> None:
    assert build_kv_windows(num_frames=40, raw_window=16, first_raw_window=12) == [
        (1, 13),
        (13, 29),
        (29, 40),
    ]


def test_project_droid_actions_to_7d_uses_legacy_gripper_column() -> None:
    actions = np.zeros((3, 30), dtype=np.float32)
    actions[:, :6] = np.arange(18, dtype=np.float32).reshape(3, 6)
    actions[:, 28] = np.asarray([0.0, 0.25, 1.0], dtype=np.float32)

    projected = project_droid_actions_to_7d(actions)

    assert projected.shape == (3, 7)
    assert np.allclose(projected[:, :6], actions[:, :6])
    assert np.allclose(projected[:, 6], actions[:, 28])


def test_get_gt_state_chunk_groups_raw_actions_into_chunk_grid() -> None:
    actions = np.arange(32 * 30, dtype=np.float32).reshape(32, 30)

    chunk = get_gt_state_chunk(
        actions,
        latent_start=1,
        frame_chunk_size=4,
        action_per_frame=4,
    )

    assert chunk.shape == (7, 4, 4)
    expected = project_droid_actions_to_7d(actions[4:20]).reshape(4, 4, 7).transpose(2, 0, 1)
    assert np.allclose(chunk, expected)


def test_merge_chunk_predictions_drops_overlapping_prefix() -> None:
    action0 = np.zeros((7, 4, 16), dtype=np.float32)
    action2 = np.ones((7, 4, 16), dtype=np.float32)
    latent0 = torch.zeros((1, 48, 4, 12, 40), dtype=torch.float32)
    latent2 = torch.ones((1, 48, 4, 12, 40), dtype=torch.float32)

    merged_actions, merged_latents = merge_chunk_predictions(
        [
            {"start": 0, "actions": action0, "latents": latent0},
            {"start": 2, "actions": action2, "latents": latent2},
        ]
    )

    assert merged_actions.shape == (7, 6, 16)
    assert tuple(merged_latents.shape) == (1, 48, 6, 12, 40)
    assert np.allclose(merged_actions[:, :4], action0)
    assert np.allclose(merged_actions[:, 4:], action2[:, 2:])
    assert torch.allclose(merged_latents[:, :, :4], latent0)
    assert torch.allclose(merged_latents[:, :, 4:], latent2[:, :, 2:])


def test_shard_episode_jobs_balances_without_overlap() -> None:
    jobs = [
        EpisodeJob(
            shard="shard-000",
            episode_index=i,
            prompt=f"prompt-{i}",
            length=10,
            cam_high_path=Path(f"cam_high_{i}.mp4"),
            cam_wrist_path=Path(f"cam_wrist_{i}.mp4"),
            object_rgb_path=Path(f"object_{i}.mp4"),
            data_path=Path(f"episode_{i}.parquet"),
            object_meta={},
        )
        for i in range(10)
    ]

    worker_jobs = [shard_episode_jobs(jobs, num_workers=3, worker_index=i) for i in range(3)]

    assert [len(chunk) for chunk in worker_jobs] == [4, 3, 3]
    assert [job.episode_index for job in worker_jobs[0]] == [0, 3, 6, 9]
    assert [job.episode_index for job in worker_jobs[1]] == [1, 4, 7]
    assert [job.episode_index for job in worker_jobs[2]] == [2, 5, 8]
    assert sorted(job.episode_index for chunk in worker_jobs for job in chunk) == list(range(10))


def test_run_conditioned_episode_saves_video_and_actions(tmp_path: Path) -> None:
    model = _DummyModel()
    model.job_config = type("Cfg", (), {"frame_chunk_size": 4, "action_per_frame": 4})()
    model.action_per_frame = 4
    frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(40)]
    job = EpisodeJob(
        shard="shard-000",
        episode_index=0,
        prompt="test prompt",
        length=40,
        cam_high_path=Path("unused_cam_high.mp4"),
        cam_wrist_path=Path("unused_cam_wrist.mp4"),
        object_rgb_path=Path("unused_object.mp4"),
        data_path=Path("unused_episode.parquet"),
        object_meta={
            "visibility": [1.0 - 0.01 * i for i in range(40)],
            "confidence": [0.5 - 0.01 * i for i in range(40)],
        },
    )

    def _fake_read_video(_path: Path):
        return list(frames)

    def _fake_save_video(video_frames, save_root, fps=10):
        assert video_frames.shape == (10, 16, 16, 3)
        assert fps == 12
        save_root = Path(save_root)
        save_root.mkdir(parents=True, exist_ok=True)
        (save_root / "demo.mp4").write_bytes(b"fake-mp4")

    result = run_conditioned_episode(
        model,
        job,
        tmp_path,
        fps=12,
        read_video_fn=_fake_read_video,
        save_video_fn=_fake_save_video,
    )

    assert model.reset_prompt == "test prompt"
    assert model.compute_obs is not None
    first_compute_obs = model.compute_calls[0]
    assert len(first_compute_obs["obs"]) == 12
    assert np.allclose(
        first_compute_obs["object_visibility"],
        np.asarray([0.99 - 0.01 * i for i in range(12)], dtype=np.float32),
    )
    assert np.allclose(
        first_compute_obs["object_confidence"],
        np.asarray([0.49 - 0.01 * i for i in range(12)], dtype=np.float32),
    )
    assert np.allclose(first_compute_obs["state"], np.load(tmp_path / "action1.npy"))
    assert model.infer_calls[1][1] == 4
    assert (tmp_path / "demo.mp4").exists()
    assert (tmp_path / "action1.npy").exists()
    assert (tmp_path / "action3.npy").exists()
    assert (tmp_path / "actions_all.npy").exists()
    assert result["status"] == "ok"
    assert result["action1_shape"] == [7, 4, 16]
    assert result["action3_shape"] == [7, 4, 16]
    assert result["actions_all_shape"] == [7, 10, 16]


def test_run_conditioned_episode_keeps_arm_stream_in_all_kv_windows(tmp_path: Path) -> None:
    class _LongEpisodeModel(_DummyModel):
        def decode_one_video(self, latents, output_type):
            assert output_type == "np"
            return [np.zeros((latents.shape[2], 16, 16, 3), dtype=np.uint8)]

    model = _LongEpisodeModel()
    model.job_config = type("Cfg", (), {"frame_chunk_size": 4, "action_per_frame": 4})()
    model.action_per_frame = 4
    frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(80)]
    arm_frames = [np.full((16, 16, 3), fill_value=i, dtype=np.uint8) for i in range(80)]
    job = EpisodeJob(
        shard="shard-000",
        episode_index=1,
        prompt="arm prompt",
        length=80,
        cam_high_path=Path("unused_cam_high.mp4"),
        cam_wrist_path=Path("unused_cam_wrist.mp4"),
        object_rgb_path=Path("unused_object.mp4"),
        arm_rgb_path=Path("unused_arm.mp4"),
        data_path=Path("unused_episode.parquet"),
            object_meta={
                "visibility": [1.0 for _ in range(80)],
                "confidence": [0.5 for _ in range(80)],
            },
        )

    def _fake_read_video(path: Path):
        if path == job.arm_rgb_path:
            return list(arm_frames)
        return list(frames)

    def _fake_save_video(video_frames, save_root, fps=10):
        save_root = Path(save_root)
        save_root.mkdir(parents=True, exist_ok=True)
        (save_root / "demo.mp4").write_bytes(b"fake-mp4")

    gt_actions = np.zeros((80, 30), dtype=np.float32)

    run_conditioned_episode(
        model,
        job,
        tmp_path,
        fps=5,
        read_video_fn=_fake_read_video,
        read_action_fn=lambda _path: gt_actions,
        save_video_fn=_fake_save_video,
    )

    assert len(model.compute_calls) >= 3
    for idx, compute_obs in enumerate(model.compute_calls):
        assert "arm_rgb_high" in compute_obs, f"missing arm stream in KV window {idx}"
        assert compute_obs["arm_rgb_high"] is not None
        assert len(compute_obs["arm_rgb_high"]) > 0


def test_decode_one_video_moves_offloaded_vae_to_latent_device() -> None:
    class _DummyVAE:
        def __init__(self) -> None:
            self.dtype = torch.bfloat16
            self.to_calls = []
            self.config = type(
                "Config",
                (),
                {
                    "latents_mean": [0.0] * 48,
                    "latents_std": [1.0] * 48,
                    "z_dim": 48,
                },
            )()

        def to(self, *args):
            self.to_calls.append(args)
            return self

        def decode(self, latents, return_dict=False):
            self.decoded_shape = tuple(latents.shape)
            return (latents.clone().requires_grad_(True),)

    class _DummyVideoProcessor:
        def postprocess_video(self, video, output_type="np"):
            assert video.requires_grad is False
            return video

    server = VA_Server.__new__(VA_Server)
    server.enable_offload = True
    server.dtype = torch.bfloat16
    server.vae = _DummyVAE()
    server.video_processor = _DummyVideoProcessor()

    latents = torch.zeros((1, 48, 4, 12, 40), dtype=torch.bfloat16)
    video = server.decode_one_video(latents, "np")

    assert server.vae.to_calls[0] == (latents.device,)
    assert server.vae.to_calls[1] == (torch.bfloat16,)
    assert server.vae.decoded_shape == (1, 48, 4, 12, 40)
    assert tuple(video.shape) == (1, 48, 4, 12, 40)
