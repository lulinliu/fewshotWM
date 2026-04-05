from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from wan_va.train import Trainer
from wan_va.wan_va_server import VA_Server


class _DummyCacheModule:
    def __init__(self):
        self.calls = []

    def clear_cache(self, cache_name):
        self.calls.append(("clear_cache", cache_name))

    def create_empty_cache(self, cache_name, attn_window, latent_token_per_chunk, action_token_per_chunk, device, dtype, batch_size, object_token_per_chunk=0, arm_token_per_chunk=0):
        self.calls.append(
            (
                "create_empty_cache",
                cache_name,
                attn_window,
                latent_token_per_chunk,
                action_token_per_chunk,
                object_token_per_chunk,
                arm_token_per_chunk,
                batch_size,
            )
        )


class _DummyStreamingVAE:
    def clear_cache(self):
        return None


class _DummyPosterior:
    def __init__(self, latent):
        self._latent = latent

    def mode(self):
        return self._latent


class _RecordingVAE:
    def __init__(self):
        self.calls = []
        self.config = SimpleNamespace(
            latents_mean=[0.0] * 48,
            latents_std=[1.0] * 48,
        )

    def parameters(self):
        return iter([torch.zeros(1)])

    def encode(self, video, return_dict=False):
        self.calls.append(("encode", tuple(video.shape), return_dict))
        latent = torch.zeros((video.shape[0], 48, video.shape[2], 12, 20), dtype=video.dtype, device=video.device)
        return (_DummyPosterior(latent),)


class _CompressingRecordingVAE(_RecordingVAE):
    def encode(self, video, return_dict=False):
        self.calls.append(("encode", tuple(video.shape), return_dict))
        latent_frames = 1 if video.shape[2] <= 4 else video.shape[2]
        latent = torch.zeros((video.shape[0], 48, latent_frames, 12, 20), dtype=video.dtype, device=video.device)
        return (_DummyPosterior(latent),)


def test_train_prepare_input_dict_includes_object_stream_metadata() -> None:
    trainer = Trainer.__new__(Trainer)
    trainer.train_scheduler_latent = object()
    trainer.train_scheduler_action = object()
    trainer._add_noise = lambda latent, **kwargs: {
        "timesteps": torch.zeros((1, latent.shape[2]), dtype=torch.float32),
        "noisy_latents": latent,
        "targets": latent,
        "latent": latent,
        "cond_timesteps": torch.zeros((1, latent.shape[2]), dtype=torch.float32),
        "grid_id": torch.zeros((1, 4, latent.shape[2] * max(latent.shape[-2], 1) * max(latent.shape[-1], 1)), dtype=torch.float32),
    }
    batch_dict = {
        "latents": torch.zeros((1, 48, 2, 16, 20), dtype=torch.float32),
        "actions": torch.zeros((1, 7, 2, 8, 1), dtype=torch.float32),
        "actions_mask": torch.ones((1, 7, 2, 8, 1), dtype=torch.bool),
        "text_emb": torch.zeros((1, 512, 16), dtype=torch.float32),
        "object_dict": {
            "latents": torch.zeros((1, 48, 2, 16, 20), dtype=torch.float32),
            "visibility": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
            "confidence": torch.tensor([[0.8, 0.2]], dtype=torch.float32),
            "frame_ids": [0, 1],
        },
    }

    input_dict = trainer._prepare_input_dict(batch_dict)

    assert "object_dict" in input_dict
    assert torch.equal(input_dict["object_dict"]["visibility"], batch_dict["object_dict"]["visibility"])
    assert torch.equal(input_dict["object_dict"]["confidence"], batch_dict["object_dict"]["confidence"])
    assert input_dict["object_dict"]["frame_ids"] == [0, 1]


def test_convert_input_format_moves_nested_object_tensors_only() -> None:
    trainer = Trainer.__new__(Trainer)
    trainer.device = torch.device("cpu")
    batch_dict = {
        "latents": torch.zeros((1, 48, 2, 16, 20), dtype=torch.float32),
        "object_dict": {
            "latents": torch.zeros((1, 48, 2, 16, 20), dtype=torch.float32),
            "visibility": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
            "confidence": torch.tensor([[0.8, 0.2]], dtype=torch.float32),
            "frame_ids": [0, 1],
        },
    }

    out = trainer.convert_input_format(batch_dict)

    assert out["latents"].device.type == "cpu"
    assert out["object_dict"]["latents"].device.type == "cpu"
    assert out["object_dict"]["visibility"].device.type == "cpu"
    assert out["object_dict"]["confidence"].device.type == "cpu"
    assert out["object_dict"]["frame_ids"] == [0, 1]


def test_server_prepare_input_accepts_object_observation() -> None:
    server = VA_Server.__new__(VA_Server)
    server.device = torch.device("cpu")
    server.dtype = torch.float32
    server.use_cfg = False
    server.prompt_embeds = torch.zeros((1, 512, 16), dtype=torch.float32)
    server.action_mask = torch.ones((7,), dtype=torch.bool)

    result = server._prepare_latent_input(
        latent_model_input=torch.zeros((1, 48, 2, 16, 20), dtype=torch.float32),
        action_model_input=torch.zeros((1, 7, 2, 8, 1), dtype=torch.float32),
        object_model_input=torch.zeros((1, 48, 2, 16, 20), dtype=torch.float32),
        object_visibility=torch.tensor([1.0, 0.0], dtype=torch.float32),
        object_confidence=torch.tensor([0.9, 0.1], dtype=torch.float32),
        frame_st_id=0,
    )

    assert "object_res_lst" in result
    assert tuple(result["object_res_lst"]["noisy_latents"].shape) == (1, 48, 2, 16, 20)
    assert torch.equal(result["object_res_lst"]["visibility"], torch.tensor([[1.0, 0.0]], dtype=torch.float32))
    assert torch.equal(result["object_res_lst"]["confidence"], torch.tensor([[0.9, 0.1]], dtype=torch.float32))


def test_compute_kv_cache_accounts_for_object_tokens() -> None:
    server = VA_Server.__new__(VA_Server)
    server.cache_name = "pos"
    server.job_config = SimpleNamespace(
        guidance_scale=1,
        action_guidance_scale=1,
        action_per_frame=8,
        height=256,
        width=320,
        env_type="none",
        obs_cam_keys=["observation.images.cam_high", "observation.images.cam_wrist"],
        frame_chunk_size=2,
        patch_size=(1, 2, 2),
        attn_window=4,
        action_dim=7,
        used_action_channel_ids=list(range(7)),
        norm_stat={"q01": [0.0] * 7, "q99": [1.0] * 7},
        action_norm_method="quantiles",
    )
    server.dtype = torch.float32
    server.device = torch.device("cpu")
    server.transformer = _DummyCacheModule()
    server.streaming_vae = _DummyStreamingVAE()
    server.prompt_embeds = None
    server.negative_prompt_embeds = None
    server.env_type = "none"
    server.save_root = "/tmp/object_condition_server"

    server._reset(prompt=None)

    create_call = [call for call in server.transformer.calls if call[0] == "create_empty_cache"][0]
    assert create_call[5] == server.job_config.frame_chunk_size * 80
    assert create_call[6] == server.job_config.frame_chunk_size * 80


def test_inference_does_not_invent_future_object_tokens() -> None:
    server = VA_Server.__new__(VA_Server)
    server.device = torch.device("cpu")
    server.dtype = torch.float32
    server.use_cfg = False
    server.prompt_embeds = torch.zeros((1, 512, 16), dtype=torch.float32)
    server.action_mask = torch.ones((7,), dtype=torch.bool)

    result = server._prepare_latent_input(
        latent_model_input=torch.zeros((1, 48, 2, 16, 20), dtype=torch.float32),
        action_model_input=torch.zeros((1, 7, 2, 8, 1), dtype=torch.float32),
        object_model_input=None,
        frame_st_id=4,
    )

    assert "object_res_lst" not in result


def test_server_postprocess_returns_7d_actions() -> None:
    server = VA_Server.__new__(VA_Server)
    server.action_norm_method = "quantiles"
    server.actions_q01 = torch.zeros((7, 1, 1), dtype=torch.float32)
    server.actions_q99 = torch.ones((7, 1, 1), dtype=torch.float32)
    server.job_config = SimpleNamespace(used_action_channel_ids=list(range(7)))

    action = torch.zeros((1, 7, 2, 4, 1), dtype=torch.float32)

    out = server.postprocess_action(action)

    assert out.shape == (7, 2, 4)


def test_get_initial_action_cond_uses_raw_zero_padding_when_state_missing() -> None:
    server = VA_Server.__new__(VA_Server)
    server.job_config = SimpleNamespace(action_dim=7)
    server.action_per_frame = 4
    calls = []

    def _fake_preprocess_action(action):
        calls.append(action.copy())
        return torch.full((1, 7, 1, 4, 1), fill_value=3.0, dtype=torch.float32)

    server.preprocess_action = _fake_preprocess_action

    out = server._get_initial_action_cond({"obs": {}})

    assert len(calls) == 1
    assert calls[0].shape == (7, 1, 4)
    assert np.allclose(calls[0], 0.0)
    assert torch.equal(out, torch.full((1, 7, 1, 4, 1), fill_value=3.0, dtype=torch.float32))


def test_get_initial_action_cond_prefers_provided_state() -> None:
    server = VA_Server.__new__(VA_Server)
    server.job_config = SimpleNamespace(action_dim=7)
    server.action_per_frame = 4
    seen = {}

    def _fake_preprocess_action(action):
        seen["action"] = action.copy()
        return torch.full((1, 7, 1, 4, 1), fill_value=5.0, dtype=torch.float32)

    server.preprocess_action = _fake_preprocess_action
    provided_state = np.ones((7, 1, 4), dtype=np.float32)

    out = server._get_initial_action_cond({"obs": {}, "state": provided_state})

    assert np.allclose(seen["action"], provided_state)
    assert torch.equal(out, torch.full((1, 7, 1, 4, 1), fill_value=5.0, dtype=torch.float32))


def test_encode_obs_clears_streaming_vae_cache_before_encoding() -> None:
    server = VA_Server.__new__(VA_Server)
    server.height = 192
    server.width = 320
    server.env_type = "none"
    server.dtype = torch.float32
    server.device = torch.device("cpu")
    server.job_config = SimpleNamespace(
        obs_cam_keys=["observation.images.cam_high", "observation.images.cam_wrist"]
    )
    server.vae = _RecordingVAE()
    obs = {
        "obs": {
            "observation.images.cam_high": torch.zeros((192, 320, 3), dtype=torch.uint8).numpy(),
            "observation.images.cam_wrist": torch.zeros((192, 320, 3), dtype=torch.uint8).numpy(),
        }
    }

    server._encode_obs(obs)

    assert server.vae.calls[0] == ("encode", (2, 3, 1, 192, 320), False)


def test_encode_object_obs_clears_streaming_vae_cache_before_encoding() -> None:
    server = VA_Server.__new__(VA_Server)
    server.height = 192
    server.width = 320
    server.dtype = torch.float32
    server.device = torch.device("cpu")
    server.vae = _CompressingRecordingVAE()
    obs = {
        "object_rgb_high": [
            torch.zeros((192, 320, 3), dtype=torch.uint8).numpy()
            for _ in range(4)
        ]
    }

    server._encode_object_obs(obs)

    assert server.vae.calls[0] == ("encode", (1, 3, 4, 192, 320), False)


def test_align_object_signal_to_latent_frames_uses_object_source_frame_pattern() -> None:
    out = VA_Server._align_object_signal_to_latent_frames(
        signal=torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5], dtype=torch.float32),
        num_raw_frames=5,
        num_latent_frames=2,
        device=torch.device("cpu"),
    )

    assert torch.equal(out, torch.tensor([0.1, 0.2], dtype=torch.float32))


def test_encode_object_obs_aligns_visibility_and_confidence_to_latent_frames() -> None:
    server = VA_Server.__new__(VA_Server)
    server.height = 192
    server.width = 320
    server.dtype = torch.float32
    server.device = torch.device("cpu")
    server.vae = _CompressingRecordingVAE()
    obs = {
        "object_rgb_high": [
            torch.zeros((192, 320, 3), dtype=torch.uint8).numpy()
            for _ in range(4)
        ],
        "object_visibility": torch.tensor([1.0, 0.8, 0.6, 0.4], dtype=torch.float32).numpy(),
        "object_confidence": torch.tensor([0.9, 0.7, 0.5, 0.3], dtype=torch.float32).numpy(),
    }

    _, visibility, confidence = server._encode_object_obs(obs)

    assert torch.equal(visibility, torch.tensor([1.0], dtype=torch.float32))
    assert torch.equal(confidence, torch.tensor([0.9], dtype=torch.float32))
