# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from easydict import EasyDict

from .shared_config import va_shared_cfg

va_droid_cfg = EasyDict(__name__='Config: VA droid')
va_droid_cfg.update(va_shared_cfg)

va_droid_cfg.wan22_pretrained_model_name_or_path = "/path/to/pretrained/model"

va_droid_cfg.attn_window = 30
va_droid_cfg.frame_chunk_size = 4
va_droid_cfg.env_type = 'none'

va_droid_cfg.height = 192
va_droid_cfg.width = 320
va_droid_cfg.action_dim = 7
va_droid_cfg.action_per_frame = 4
va_droid_cfg.obs_cam_keys = [
    'observation.images.cam_high',
    'observation.images.cam_wrist',
]
va_droid_cfg.object_video_key = 'observation.images.object_rgb_high'
va_droid_cfg.arm_video_key = None
va_droid_cfg.object_dropout_prob = 0.1
va_droid_cfg.object_occlusion_aug_prob = 0.1
va_droid_cfg.object_confidence_jitter_prob = 0.1
va_droid_cfg.object_high_conf_thres = 0.8
va_droid_cfg.object_low_conf_thres = 0.2
va_droid_cfg.guidance_scale = 5
va_droid_cfg.action_guidance_scale = 1

va_droid_cfg.num_inference_steps = 5
va_droid_cfg.video_exec_step = -1
va_droid_cfg.action_num_inference_steps = 10

va_droid_cfg.snr_shift = 5.0
va_droid_cfg.action_snr_shift = 1.0

va_droid_cfg.used_action_channel_ids = list(range(7))

va_droid_cfg.action_norm_method = 'quantiles'
va_droid_cfg.norm_stat = {
    "q01": [
        0.3051295876502991, -0.22647984325885773, 0.19957000017166138,
        -0.022680532187223434, -0.05553057789802551, -0.2693849802017212,
        0.0,
    ],
    "q99": [
        0.7572150230407715, 0.47736290097236633, 0.6428080797195435,
        0.9835678935050964, 0.9927203059196472, 0.28041139245033264,
        1.0,
    ],
}
