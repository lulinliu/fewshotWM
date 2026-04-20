# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from importlib import import_module

__all__ = [
    "load_transformer",
    "load_text_encoder",
    "load_tokenizer",
    "load_vae",
    "WanVAEStreamingWrapper",
]


def __getattr__(name):
    if name in __all__:
        utils_module = import_module(".utils", __name__)
        value = getattr(utils_module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
