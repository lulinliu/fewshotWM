# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from importlib import import_module

__all__ = ["MultiLatentLeRobotDataset"]


def __getattr__(name):
    if name == "MultiLatentLeRobotDataset":
        dataset_module = import_module(".lerobot_latent_dataset", __name__)
        value = dataset_module.MultiLatentLeRobotDataset
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
