# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from .va_franka_cfg import va_franka_cfg
from .va_robotwin_cfg import va_robotwin_cfg
from .va_droid_cfg import va_droid_cfg
from .va_droid_arm_cfg import va_droid_arm_cfg
from .va_franka_i2va import va_franka_i2va_cfg
from .va_robotwin_i2va import va_robotwin_i2va_cfg
from .va_droid_i2va import va_droid_i2va_cfg
from .va_droid_arm_i2va import va_droid_arm_i2va_cfg
from .va_robotwin_train_cfg import va_robotwin_train_cfg
from .va_droid_train_cfg import va_droid_train_cfg
from .va_droid_arm_train_cfg import va_droid_arm_train_cfg
from .va_demo_train_cfg import va_demo_train_cfg
from .va_demo_cfg import va_demo_cfg
from .va_demo_i2va import va_demo_i2va_cfg

VA_CONFIGS = {
    'robotwin': va_robotwin_cfg,
    'franka': va_franka_cfg,
    'droid': va_droid_cfg,
    'droid_arm': va_droid_arm_cfg,
    'robotwin_i2av': va_robotwin_i2va_cfg,
    'franka_i2av': va_franka_i2va_cfg,
    'droid_i2av': va_droid_i2va_cfg,
    'droid_arm_i2av': va_droid_arm_i2va_cfg,
    'robotwin_train': va_robotwin_train_cfg,
    'droid_train': va_droid_train_cfg,
    'droid_arm_train': va_droid_arm_train_cfg,
    'demo': va_demo_cfg,
    'demo_train': va_demo_train_cfg,
    'demo_i2av': va_demo_i2va_cfg,
}
