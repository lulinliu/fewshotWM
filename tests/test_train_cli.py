from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

from wan_va import train
from wan_va.configs import VA_CONFIGS
from wan_va.distributed import util as dist_util


def test_droid_train_config_is_registered() -> None:
    assert "droid_train" in VA_CONFIGS


def test_build_config_applies_droid_smoke_overrides() -> None:
    parser = train.build_arg_parser()
    args = parser.parse_args(
        [
            "--config-name",
            "droid_train",
            "--dataset-path",
            "/tmp/droid_dataset",
            "--empty-emb-path",
            "/tmp/droid_dataset/empty_emb.pt",
            "--num-steps",
            "1",
            "--batch-size",
            "2",
            "--gradient-accumulation-steps",
            "3",
            "--load-worker",
            "0",
            "--dataset-init-worker",
            "1",
            "--enable-wandb",
            "false",
        ]
    )

    config = train.build_config(args)

    assert config.dataset_path == "/tmp/droid_dataset"
    assert config.empty_emb_path == "/tmp/droid_dataset/empty_emb.pt"
    assert config.num_steps == 1
    assert config.batch_size == 2
    assert config.gradient_accumulation_steps == 3
    assert config.load_worker == 0
    assert config.dataset_init_worker == 1
    assert config.enable_wandb is False
    assert config.obs_cam_keys == [
        "observation.images.cam_high",
        "observation.images.cam_wrist",
    ]
    assert config.object_video_key == "observation.images.object_rgb_high"


def test_init_distributed_skips_process_group_for_single_process(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    monkeypatch.setattr(dist_util.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        dist_util.torch.cuda,
        "set_device",
        lambda local_rank: calls.append(("set_device", local_rank)),
    )
    monkeypatch.setattr(
        dist_util.dist,
        "init_process_group",
        lambda **kwargs: calls.append(("init_process_group", kwargs)),
    )

    dist_util.init_distributed(world_size=1, local_rank=0, rank=0)

    assert calls == [("set_device", 0)]


def test_init_distributed_passes_device_id_for_multi_process(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    monkeypatch.setattr(dist_util.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        dist_util.torch.cuda,
        "set_device",
        lambda local_rank: calls.append(("set_device", local_rank)),
    )
    monkeypatch.setattr(
        dist_util.dist,
        "init_process_group",
        lambda **kwargs: calls.append(("init_process_group", kwargs)),
    )

    dist_util.init_distributed(world_size=8, local_rank=3, rank=3)

    assert calls == [
        ("set_device", 3),
        (
            "init_process_group",
            {
                "backend": "nccl",
                "init_method": "env://",
                "rank": 3,
                "world_size": 8,
                "device_id": 3,
            },
        ),
    ]


def test_modules_utils_imports_without_loading_vae_dependencies() -> None:
    utils = importlib.import_module("wan_va.modules.utils")

    assert hasattr(utils, "load_transformer")


def test_resolve_pretrained_root_rejects_placeholder(tmp_path) -> None:
    args = SimpleNamespace(pretrained_root=None)
    config = SimpleNamespace(wan22_pretrained_model_name_or_path="/path/to/pretrained/model")

    with pytest.raises(FileNotFoundError, match="Provide --pretrained-root"):
        train.resolve_pretrained_root(args, config)


def test_resolve_dataset_init_worker_defaults_to_one_when_load_worker_zero() -> None:
    config = SimpleNamespace(load_worker=0)

    assert train.resolve_dataset_init_worker(config) == 1


def test_resolve_dataset_init_worker_forces_single_worker_for_distributed_training() -> None:
    config = SimpleNamespace(load_worker=2, dataset_init_worker=2, world_size=128)

    assert train.resolve_dataset_init_worker(config) == 1


def test_load_transformer_materializes_object_patch_embedding(monkeypatch: pytest.MonkeyPatch) -> None:
    utils = importlib.import_module("wan_va.modules.utils")
    calls = {}

    class _DummyModel(train.torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.object_patch_embedding_mlp = train.torch.nn.Linear(4, 3, device="meta")

        def to(self, device):
            if self.object_patch_embedding_mlp.weight.is_meta:
                raise NotImplementedError("meta tensor not materialized")
            calls["device"] = device
            return self

    def _fake_from_pretrained(path, **kwargs):
        calls["path"] = path
        calls["kwargs"] = kwargs
        return _DummyModel()

    monkeypatch.setattr(utils.WanTransformer3DModel, "from_pretrained", _fake_from_pretrained)

    model = utils.load_transformer(
        "/tmp/fake_transformer",
        torch_dtype=train.torch.float32,
        torch_device="cpu",
    )

    assert isinstance(model, _DummyModel)
    assert calls["path"] == "/tmp/fake_transformer"
    assert not model.object_patch_embedding_mlp.weight.is_meta


def test_set_gradient_sync_is_noop_for_plain_modules() -> None:
    trainer = train.Trainer.__new__(train.Trainer)
    trainer.transformer = object()

    trainer._set_gradient_sync(True)


def test_run_destroys_process_group_after_training(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    dummy_config = SimpleNamespace()
    dummy_args = SimpleNamespace(config_name="droid_train", pretrained_root=None, save_root=None)

    class _DummyTrainer:
        def __init__(self, config):
            calls.append(("trainer_init", config))

        def train(self):
            calls.append(("trainer_train", None))

    monkeypatch.setattr(train, "build_config", lambda args: dummy_config)
    monkeypatch.setattr(train, "resolve_pretrained_root", lambda args, config: "/tmp/pretrained")
    monkeypatch.setattr(train, "init_distributed", lambda world_size, local_rank, rank: calls.append(("init_distributed", world_size, local_rank, rank)))
    monkeypatch.setattr(train, "Trainer", _DummyTrainer)
    monkeypatch.setattr(train.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(train.dist, "destroy_process_group", lambda: calls.append(("destroy_process_group", None)))
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "8")

    train.run(dummy_args)

    assert ("destroy_process_group", None) in calls
