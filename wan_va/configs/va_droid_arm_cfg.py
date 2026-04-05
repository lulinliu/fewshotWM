# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from easydict import EasyDict

from .va_droid_cfg import va_droid_cfg


va_droid_arm_cfg = EasyDict(__name__="Config: VA droid arm")
va_droid_arm_cfg.update(va_droid_cfg)
va_droid_arm_cfg.arm_video_key = "observation.images.arm_rgb_high"
