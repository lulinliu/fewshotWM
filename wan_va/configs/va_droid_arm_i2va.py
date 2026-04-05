# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from easydict import EasyDict

from .va_droid_arm_cfg import va_droid_arm_cfg


va_droid_arm_i2va_cfg = EasyDict(__name__="Config: VA droid arm i2va")
va_droid_arm_i2va_cfg.update(va_droid_arm_cfg)

va_droid_arm_i2va_cfg.infer_mode = "i2va"
va_droid_arm_i2va_cfg.sample_root = "/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1_infer_sample64_seed0_20260330_arm"
va_droid_arm_i2va_cfg.episode_limit = None
va_droid_arm_i2va_cfg.action_per_frame = 4
va_droid_arm_i2va_cfg.fps = 5
