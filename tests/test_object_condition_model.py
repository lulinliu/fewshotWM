from __future__ import annotations

import importlib

import torch

from wan_va.modules.model import FlexAttnFunc, WanTransformer3DModel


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


def test_object_input_embed_outputs_80_tokens_per_frame() -> None:
    model = _build_small_model()
    object_dict = {
        "latents": torch.zeros((1, 48, 2, 16, 20), dtype=torch.float32),
        "visibility": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        "confidence": torch.tensor([[0.9, 0.2]], dtype=torch.float32),
    }

    hidden_states = model._input_embed(object_dict, input_type="object")

    assert tuple(hidden_states.shape) == (1, 160, 16)


def test_build_sequence_metadata_supports_five_streams() -> None:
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
    action_dict = {
        "noisy_latents": torch.zeros((1, 30, 2, 8, 1), dtype=torch.float32),
        "latent": torch.zeros((1, 30, 2, 8, 1), dtype=torch.float32),
        "timesteps": torch.zeros((1, 2), dtype=torch.float32),
        "cond_timesteps": torch.zeros((1, 2), dtype=torch.float32),
        "grid_id": torch.zeros((1, 4, 16), dtype=torch.float32),
    }

    metadata = model._build_sequence_metadata(latent_dict, object_dict, action_dict, chunk_size=1)

    assert set(metadata.keys()) == {"seq_ids", "frame_ids", "noise_ids", "full_grid_id", "split_list"}
    assert len(metadata["split_list"]) == 6
    assert metadata["split_list"][2] == 160


def test_noisy_query_cannot_read_same_frame_object_clean_tokens() -> None:
    seq_ids = torch.tensor([0, 0], dtype=torch.long)
    frame_ids = torch.tensor([0, 0], dtype=torch.long)
    noise_ids = torch.tensor([0, 1], dtype=torch.long)
    mask_fn = FlexAttnFunc._get_mask_mod(seq_ids, frame_ids, noise_ids, window_size=8)

    allowed = mask_fn(
        torch.tensor(0),
        torch.tensor(0),
        torch.tensor(0),
        torch.tensor(1),
    )

    assert bool(allowed) is False


def test_compile_toggle_can_be_disabled(monkeypatch) -> None:
    monkeypatch.setenv("WANVA_DISABLE_COMPILE", "1")
    model_module = importlib.import_module("wan_va.modules.model")

    assert model_module._compile_enabled() is False
