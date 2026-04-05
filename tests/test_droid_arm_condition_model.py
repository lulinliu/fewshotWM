from __future__ import annotations

import torch

from wan_va.modules.model import WanTransformer3DModel


def _build_small_model() -> WanTransformer3DModel:
    return WanTransformer3DModel(
        patch_size=[1, 2, 2],
        num_attention_heads=2,
        attention_head_dim=8,
        in_channels=48,
        out_channels=48,
        action_dim=30,
        text_dim=16,
        freq_dim=8,
        ffn_dim=64,
        num_layers=1,
        cross_attn_norm=True,
        eps=1e-6,
        rope_max_seq_len=512,
        pos_embed_seq_len=None,
        attn_mode="torch",
    )


def test_arm_input_embed_outputs_80_tokens_per_frame() -> None:
    model = _build_small_model()
    arm_dict = {
        "latents": torch.zeros((1, 48, 2, 16, 20), dtype=torch.float32),
        "frame_ids": [0, 1],
    }

    hidden_states = model._input_embed(arm_dict, input_type="arm")

    assert tuple(hidden_states.shape) == (1, 160, 16)


def test_build_sequence_metadata_supports_six_streams() -> None:
    model = _build_small_model()
    latent_dict = {
        "noisy_latents": torch.zeros((1, 48, 2, 16, 20), dtype=torch.float32),
        "latent": torch.zeros((1, 48, 2, 16, 20), dtype=torch.float32),
        "timesteps": torch.zeros((1, 2), dtype=torch.float32),
        "cond_timesteps": torch.zeros((1, 2), dtype=torch.float32),
        "grid_id": torch.zeros((1, 4, 160), dtype=torch.float32),
    }
    object_dict = {
        "latents": torch.zeros((1, 48, 2, 16, 20), dtype=torch.float32),
        "visibility": torch.ones((1, 2), dtype=torch.float32),
        "confidence": torch.ones((1, 2), dtype=torch.float32),
        "frame_ids": [0, 1],
    }
    arm_dict = {
        "latents": torch.zeros((1, 48, 2, 16, 20), dtype=torch.float32),
        "frame_ids": [0, 1],
    }
    action_dict = {
        "noisy_latents": torch.zeros((1, 30, 2, 8, 1), dtype=torch.float32),
        "latent": torch.zeros((1, 30, 2, 8, 1), dtype=torch.float32),
        "timesteps": torch.zeros((1, 2), dtype=torch.float32),
        "cond_timesteps": torch.zeros((1, 2), dtype=torch.float32),
        "grid_id": torch.zeros((1, 4, 16), dtype=torch.float32),
    }

    metadata = model._build_sequence_metadata(latent_dict, object_dict, action_dict, chunk_size=1, arm_dict=arm_dict)

    assert set(metadata.keys()) == {"seq_ids", "frame_ids", "noise_ids", "full_grid_id", "split_list"}
    assert len(metadata["split_list"]) == 7
    assert metadata["split_list"][2] == 160
    assert metadata["split_list"][3] == 160
