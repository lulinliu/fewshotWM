from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from wan_va.wan_va_server import VA_Server


class _DummyCacheModule:
    def __init__(self):
        self.calls = []

    def clear_cache(self, cache_name):
        self.calls.append(("clear_cache", cache_name))

    def create_empty_cache(
        self,
        cache_name,
        attn_window,
        latent_token_per_chunk,
        action_token_per_chunk,
        device,
        dtype,
        batch_size,
        object_token_per_chunk=0,
        arm_token_per_chunk=0,
    ):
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


def test_prepare_input_accepts_arm_observation_without_extra_metadata() -> None:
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
        arm_model_input=torch.zeros((1, 48, 2, 16, 20), dtype=torch.float32),
        frame_st_id=0,
    )

    assert "arm_res_lst" in result
    assert tuple(result["arm_res_lst"]["noisy_latents"].shape) == (1, 48, 2, 16, 20)
    assert "visibility" not in result["arm_res_lst"]
    assert "confidence" not in result["arm_res_lst"]


def test_reset_accounts_for_arm_tokens() -> None:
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
    server.save_root = "/tmp/arm_condition_server"

    server._reset(prompt=None)

    create_call = [call for call in server.transformer.calls if call[0] == "create_empty_cache"][0]
    assert create_call[5] == server.job_config.frame_chunk_size * 80
    assert create_call[6] == server.job_config.frame_chunk_size * 80


def test_encode_arm_obs_accepts_arm_rgb_high() -> None:
    server = VA_Server.__new__(VA_Server)
    server.height = 192
    server.width = 320
    server.device = torch.device("cpu")
    server.dtype = torch.float32

    def _fake_encode_video_with_vae(video):
        return torch.zeros((1, 48, video.shape[2], 12, 20), dtype=torch.float32)

    server._encode_video_with_vae = _fake_encode_video_with_vae

    arm_latent = server._encode_arm_obs(
        {
            "arm_rgb_high": [
                np.zeros((32, 32, 3), dtype=np.uint8),
                np.ones((32, 32, 3), dtype=np.uint8) * 255,
            ]
        }
    )

    assert tuple(arm_latent.shape) == (1, 48, 2, 12, 20)

