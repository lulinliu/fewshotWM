from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from wan_va.wan_va_server import VA_Server


class _StopInfer(Exception):
    pass


class _DummyScheduler:
    def __init__(self) -> None:
        self.timesteps = torch.tensor([1.0], dtype=torch.float32)

    def set_timesteps(self, _steps, training=False):
        return None


def _make_server() -> VA_Server:
    server = VA_Server.__new__(VA_Server)
    server.device = torch.device("cpu")
    server.dtype = torch.float32
    server.job_config = SimpleNamespace(
        frame_chunk_size=4,
        action_dim=7,
        num_inference_steps=1,
        action_num_inference_steps=1,
        video_exec_step=-1,
        patch_size=(1, 2, 2),
        guidance_scale=1,
        action_guidance_scale=1,
    )
    server.latent_height = 12
    server.latent_width = 40
    server.action_per_frame = 16
    server.action_mask = torch.ones((7,), dtype=torch.bool)
    server.action_norm_method = "quantiles"
    server.actions_q01 = torch.zeros((7, 1, 1), dtype=torch.float32)
    server.actions_q99 = torch.ones((7, 1, 1), dtype=torch.float32)
    server.scheduler = _DummyScheduler()
    server.action_scheduler = _DummyScheduler()
    server._encode_obs = lambda obs: torch.zeros((1, 48, 1, 12, 40), dtype=torch.float32)
    return server


def test_infer_video_loop_passes_timesteps_by_keyword(monkeypatch) -> None:
    server = _make_server()
    captured = {}

    def _fake_prepare(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        raise _StopInfer()

    monkeypatch.setattr(server, "_prepare_latent_input", _fake_prepare)

    with pytest.raises(_StopInfer):
        server._infer(obs={"obs": {}}, frame_st_id=0)

    assert len(captured["args"]) == 2
    assert captured["args"][0].shape == (1, 48, 4, 12, 40)
    assert captured["args"][1] is None
    assert "object_model_input" not in captured["kwargs"]
    assert captured["kwargs"]["latent_t"] == torch.tensor(1.0)
    assert captured["kwargs"]["action_t"] == torch.tensor(1.0)
    assert captured["kwargs"]["latent_cond"] is not None
    assert captured["kwargs"]["action_cond"] is None


def test_infer_action_loop_passes_action_cond_by_keyword(monkeypatch) -> None:
    server = _make_server()
    server.job_config.video_exec_step = 0
    captured = {}

    def _fake_prepare(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        raise _StopInfer()

    monkeypatch.setattr(server, "_prepare_latent_input", _fake_prepare)

    with pytest.raises(_StopInfer):
        server._infer(obs={"obs": {}}, frame_st_id=0)

    assert len(captured["args"]) == 2
    assert captured["args"][0] is None
    assert captured["args"][1].shape == (1, 7, 4, 16, 1)
    assert "object_model_input" not in captured["kwargs"]
    assert captured["kwargs"]["latent_t"] == torch.tensor(1.0)
    assert captured["kwargs"]["action_t"] == torch.tensor(1.0)
    assert captured["kwargs"]["latent_cond"] is None
    assert captured["kwargs"]["action_cond"] is not None


def test_repeat_input_for_cfg_repeats_object_latents_with_visibility() -> None:
    server = VA_Server.__new__(VA_Server)
    server.use_cfg = True
    server.dtype = torch.float32
    server.prompt_embeds = torch.zeros((1, 512, 16), dtype=torch.float32)
    server.negative_prompt_embeds = torch.ones((1, 512, 16), dtype=torch.float32)

    object_dict = {
        "latents": torch.zeros((1, 48, 2, 12, 20), dtype=torch.float32),
        "noisy_latents": torch.zeros((1, 48, 2, 12, 20), dtype=torch.float32),
        "text_emb": torch.zeros((1, 512, 16), dtype=torch.float32),
        "grid_id": torch.zeros((4, 120), dtype=torch.float32),
        "timesteps": torch.zeros((2,), dtype=torch.float32),
        "visibility": torch.ones((1, 2), dtype=torch.float32),
        "confidence": torch.ones((1, 2), dtype=torch.float32),
    }

    out = server._repeat_input_for_cfg(object_dict)

    assert out["latents"].shape[0] == 2
    assert out["noisy_latents"].shape[0] == 2
    assert out["visibility"].shape[0] == 2
    assert out["confidence"].shape[0] == 2
