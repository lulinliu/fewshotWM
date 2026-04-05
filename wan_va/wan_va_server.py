# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import argparse
import os
import sys
import time
from functools import partial
from pathlib import Path

from wan_va.flash_attn_compat import install_flash_attn_stub_if_needed

install_flash_attn_stub_if_needed()

from PIL import Image
from diffusers.video_processor import VideoProcessor
from diffusers.utils import export_to_video

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from configs import VA_CONFIGS
from distributed.fsdp import shard_model
from distributed.util import _configure_model, init_distributed
from utils import (
    FlowMatchScheduler,
    data_seq_to_patch,
    get_mesh_id,
    init_logger,
    logger,
    run_async_server_mode,
    save_async,
)


def _save_video_artifacts(video_frames, save_root, fps=10):
    os.makedirs(save_root, exist_ok=True)
    mp4_path = os.path.join(save_root, "demo.mp4")
    try:
        export_to_video(video_frames, mp4_path, fps=fps)
        logger.info(f"Saved demo video to {mp4_path}")
        return
    except Exception as exc:
        logger.warning(
            f"Failed to export mp4 to {mp4_path}: {exc}. "
            "Falling back to GIF and PNG frames."
        )

    pil_frames = [Image.fromarray(np.asarray(frame).astype(np.uint8)) for frame in video_frames]
    gif_path = os.path.join(save_root, "demo.gif")
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=max(1, int(1000 / fps)),
        loop=0,
    )
    logger.info(f"Saved demo GIF to {gif_path}")

    frames_dir = os.path.join(save_root, "demo_frames")
    os.makedirs(frames_dir, exist_ok=True)
    for frame_idx, frame in enumerate(pil_frames):
        frame.save(os.path.join(frames_dir, f"{frame_idx:04d}.png"))
    logger.info(f"Saved demo frames to {frames_dir}")


class VA_Server:

    def __init__(self, job_config):
        self.cache_name = 'pos'
        self.job_config = job_config
        self.save_root = job_config.save_root
        self.dtype = job_config.param_dtype
        self.device = torch.device(f"cuda:{job_config.local_rank}")
        self.enable_offload = getattr(job_config, 'enable_offload', True)  # offload vae & text_encoder to save vram

        self.scheduler = FlowMatchScheduler(shift=self.job_config.snr_shift,
                                            sigma_min=0.0,
                                            extra_one_step=True)
        self.action_scheduler = FlowMatchScheduler(
            shift=self.job_config.action_snr_shift,
            sigma_min=0.0,
            extra_one_step=True)
        self.scheduler.set_timesteps(1000, training=True)
        self.action_scheduler.set_timesteps(1000, training=True)

        from modules.utils import (
            WanVAEStreamingWrapper,
            load_text_encoder,
            load_tokenizer,
            load_transformer,
            load_vae,
        )
        self.vae = load_vae(
            os.path.join(job_config.wan22_pretrained_model_name_or_path,
                         'vae'),
            torch_dtype=self.dtype,
            torch_device='cpu' if self.enable_offload else self.device,
        )
        self.streaming_vae = WanVAEStreamingWrapper(self.vae)

        self.tokenizer = load_tokenizer(
            os.path.join(job_config.wan22_pretrained_model_name_or_path,
                         'tokenizer'), )

        self.text_encoder = load_text_encoder(
            os.path.join(job_config.wan22_pretrained_model_name_or_path,
                         'text_encoder'),
            torch_dtype=self.dtype,
            torch_device='cpu' if self.enable_offload else self.device,
        )

        self.transformer = load_transformer(
            os.path.join(job_config.wan22_pretrained_model_name_or_path,
                         'transformer'),
            torch_dtype=self.dtype,
            torch_device=self.device,
            action_dim=job_config.action_dim,
        )
        shard_fn = shard_model
        self.transformer = _configure_model(model=self.transformer,
                                            shard_fn=shard_fn,
                                            param_dtype=self.dtype,
                                            device=self.device,
                                            eval_mode=True,
                                            )

        self.env_type = job_config.env_type
        self.streaming_vae_half = None
        if self.env_type == 'robotwin_tshape':
            vae_half = load_vae(
                os.path.join(job_config.wan22_pretrained_model_name_or_path,
                             'vae'),
                torch_dtype=self.dtype,
                torch_device='cpu' if self.enable_offload else self.device,
            )
            self.streaming_vae_half = WanVAEStreamingWrapper(vae_half)

    def _get_t5_prompt_embeds(
        self,
        prompt=None,
        num_videos_per_prompt=1,
        max_sequence_length=512,
        device=None,
        dtype=None,
    ):
        device = device or self.device
        dtype = dtype or self.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        from diffusers.pipelines.wan.pipeline_wan import prompt_clean
        prompt = [prompt_clean(u) for u in prompt]
        batch_size = len(prompt)

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        text_encoder_device = next(self.text_encoder.parameters()).device
        prompt_embeds = self.text_encoder(text_input_ids.to(text_encoder_device),
                                          mask.to(text_encoder_device)).last_hidden_state
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        prompt_embeds = torch.stack([
            torch.cat(
                [u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))])
            for u in prompt_embeds
        ],
                                    dim=0)

        # duplicate text embeddings for each generation per prompt, using mps friendly method
        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_videos_per_prompt,
                                           seq_len, -1)

        return prompt_embeds.to(device)

    def encode_prompt(
        self,
        prompt,
        negative_prompt=None,
        do_classifier_free_guidance=True,
        num_videos_per_prompt=1,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        max_sequence_length=226,
        device=None,
        dtype=None,
    ):
        r"""
        TODO
        """
        device = device or self.device
        dtype = dtype or self.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        if prompt is not None:
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        if prompt_embeds is None:
            prompt_embeds = self._get_t5_prompt_embeds(
                prompt=prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )

        if do_classifier_free_guidance and negative_prompt_embeds is None:
            negative_prompt = negative_prompt or ""
            negative_prompt = batch_size * [negative_prompt] if isinstance(
                negative_prompt, str) else negative_prompt

            if prompt is not None and type(prompt) is not type(
                    negative_prompt):
                raise TypeError(
                    f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} !="
                    f" {type(prompt)}.")
            elif batch_size != len(negative_prompt):
                raise ValueError(
                    f"`negative_prompt`: {negative_prompt} has batch size {len(negative_prompt)}, but `prompt`:"
                    f" {prompt} has batch size {batch_size}. Please make sure that passed `negative_prompt` matches"
                    " the batch size of `prompt`.")

            negative_prompt_embeds = self._get_t5_prompt_embeds(
                prompt=negative_prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )
        return prompt_embeds, negative_prompt_embeds

    def normalize_latents(
        self,
        latents: torch.Tensor,
        latents_mean: torch.Tensor,
        latents_std: torch.Tensor,
    ) -> torch.Tensor:
        latents_mean = latents_mean.view(1, -1, 1, 1,
                                         1).to(device=latents.device)
        latents_std = latents_std.view(1, -1, 1, 1,
                                       1).to(device=latents.device)
        latents = ((latents.float() - latents_mean) * latents_std).to(latents)
        return latents

    def _encode_video_with_vae(self, video: torch.Tensor) -> torch.Tensor:
        vae_device = next(self.vae.parameters()).device
        posterior = self.vae.encode(
            video.to(vae_device).to(self.dtype),
            return_dict=False,
        )[0]
        mu = posterior.mode()
        latents_mean = torch.tensor(self.vae.config.latents_mean).to(mu.device)
        latents_std = torch.tensor(self.vae.config.latents_std).to(mu.device)
        mu_norm = self.normalize_latents(mu, latents_mean, 1.0 / latents_std)
        return mu_norm.to(self.device)

    @staticmethod
    def _align_object_signal_to_latent_frames(
        signal,
        num_raw_frames: int,
        num_latent_frames: int,
        device: torch.device,
    ) -> torch.Tensor:
        signal = torch.as_tensor(signal, dtype=torch.float32, device=device).flatten()
        if signal.numel() == num_latent_frames:
            return signal
        if signal.numel() == 0:
            return torch.ones((num_latent_frames,), dtype=torch.float32, device=device)
        if signal.numel() == 1:
            return signal.repeat(num_latent_frames)
        if signal.numel() == num_raw_frames:
            source_frame_ids = [0]
            for latent_idx in range(1, num_latent_frames):
                source_frame_ids.append(1 + (latent_idx - 1) * 4)
            source_frame_ids = [min(idx, signal.numel() - 1) for idx in source_frame_ids]
            return signal[source_frame_ids]
        if signal.numel() > num_latent_frames:
            indices = torch.linspace(
                0,
                signal.numel() - 1,
                steps=num_latent_frames,
                device=device,
            ).round().long()
            return signal[indices]
        padded = torch.empty((num_latent_frames,), dtype=torch.float32, device=device)
        padded[:signal.numel()] = signal
        padded[signal.numel():] = signal[-1]
        return padded

    def preprocess_action(self, action):
        action_model_input = torch.from_numpy(action)
        if self.job_config.action_dim == 7 and action_model_input.shape[0] != 7:
            if action_model_input.shape[0] >= 29:
                action_model_input = torch.cat(
                    [action_model_input[:6], action_model_input[28:29]],
                    dim=0,
                )
            elif action_model_input.shape[0] >= 15:
                action_model_input = torch.cat(
                    [action_model_input[:6], action_model_input[14:15]],
                    dim=0,
                )
            else:
                raise ValueError(
                    f"Unsupported legacy DROID action width {action_model_input.shape[0]} for 7D conversion"
                )

        if hasattr(self.job_config, "inverse_used_action_channel_ids"):
            action_model_input_paded = F.pad(action_model_input,
                                             [0, 0, 0, 0, 0, 1],
                                             mode='constant',
                                             value=0)
            action_model_input = action_model_input_paded[
                self.job_config.inverse_used_action_channel_ids]

        if self.action_norm_method == 'quantiles':
            action_model_input = (action_model_input - self.actions_q01) / (
                self.actions_q99 - self.actions_q01 + 1e-6) * 2. - 1.
        else:
            raise NotImplementedError
        return action_model_input.unsqueeze(0).unsqueeze(-1)  # B, C, F, H, W

    def postprocess_action(self, action):
        action = action.cpu()  # B, C, F, H, W

        action = action[0, ..., 0]  #C, F, H
        if self.action_norm_method == 'quantiles':
            action = (action + 1) / 2 * (self.actions_q99 - self.actions_q01 +
                                         1e-6) + self.actions_q01
        else:
            raise NotImplementedError
        action = action.squeeze(0).detach().cpu().numpy()
        if hasattr(self.job_config, "used_action_channel_ids"):
            return action[self.job_config.used_action_channel_ids]
        return action

    def _get_initial_action_cond(self, obs):
        if "state" in obs and obs["state"] is not None:
            return self.preprocess_action(obs["state"])
        zero_action = np.zeros(
            (self.job_config.action_dim, 1, self.action_per_frame),
            dtype=np.float32,
        )
        return self.preprocess_action(zero_action)
    
    def _repeat_input_for_cfg(self, input_dict):
        if self.use_cfg:
            if 'latents' in input_dict:
                input_dict['latents'] = input_dict['latents'].repeat(2, 1, 1, 1, 1)
            input_dict['noisy_latents'] = input_dict['noisy_latents'].repeat(2, 1, 1, 1, 1)
            input_dict['text_emb'] = torch.cat([self.prompt_embeds.to(self.dtype).clone(), self.negative_prompt_embeds.to(self.dtype).clone()], dim=0)
            input_dict['grid_id'] = input_dict['grid_id'][None].repeat(2, 1, 1)
            input_dict['timesteps'] = input_dict['timesteps'][None].repeat(2, 1)
            if 'visibility' in input_dict:
                input_dict['visibility'] = input_dict['visibility'].repeat(2, 1)
            if 'confidence' in input_dict:
                input_dict['confidence'] = input_dict['confidence'].repeat(2, 1)
        else:
            input_dict['grid_id'] = input_dict['grid_id'][None]
            input_dict['timesteps'] = input_dict['timesteps'][None]
            if 'visibility' in input_dict and input_dict['visibility'].ndim == 1:
                input_dict['visibility'] = input_dict['visibility'][None]
            if 'confidence' in input_dict and input_dict['confidence'].ndim == 1:
                input_dict['confidence'] = input_dict['confidence'][None]
        return input_dict

    def _prepare_latent_input(self,
                              latent_model_input,
                              action_model_input,
                              object_model_input=None,
                              object_visibility=None,
                              object_confidence=None,
                              arm_model_input=None,
                              latent_t=0,
                              action_t=0,
                              latent_cond=None,
                              action_cond=None,
                              frame_st_id=0,
                              patch_size=(1, 2, 2)):
        logger.info(f"FRAME START ID: {frame_st_id}")
        input_dict = dict()
        if latent_model_input is not None:
            input_dict['latent_res_lst'] = {
                'noisy_latents':
                latent_model_input,
                'timesteps':
                torch.ones([latent_model_input.shape[2]],
                           dtype=torch.float32,
                           device=self.device) * latent_t,
                'grid_id':
                get_mesh_id(latent_model_input.shape[-3] // patch_size[0],
                            latent_model_input.shape[-2] // patch_size[1],
                            latent_model_input.shape[-1] // patch_size[2], 0,
                            1, frame_st_id).to(self.device),
                'text_emb':
                self.prompt_embeds.to(self.dtype).clone(),
            }
            if latent_cond is not None:
                input_dict['latent_res_lst'][
                    'noisy_latents'][:, :, 0:1] = latent_cond[:, :, 0:1]
                input_dict['latent_res_lst']['timesteps'][0:1] *= 0

        if object_model_input is not None:
            if object_visibility is None:
                object_visibility = torch.ones([object_model_input.shape[2]], dtype=torch.float32, device=self.device)
            if object_confidence is None:
                object_confidence = torch.ones([object_model_input.shape[2]], dtype=torch.float32, device=self.device)
            object_visibility = object_visibility.to(self.device)
            object_confidence = object_confidence.to(self.device)
            if object_visibility.ndim == 1:
                object_visibility = object_visibility[None]
            if object_confidence.ndim == 1:
                object_confidence = object_confidence[None]
            input_dict['object_res_lst'] = {
                'latents':
                object_model_input,
                'noisy_latents':
                object_model_input,
                'timesteps':
                torch.zeros([object_model_input.shape[2]],
                            dtype=torch.float32,
                            device=self.device),
                'grid_id':
                get_mesh_id(object_model_input.shape[-3] // patch_size[0],
                            object_model_input.shape[-2] // patch_size[1],
                            object_model_input.shape[-1] // patch_size[2], 0,
                            1, frame_st_id).to(self.device),
                'text_emb':
                self.prompt_embeds.to(self.dtype).clone(),
                'visibility':
                object_visibility,
                'confidence':
                object_confidence,
                'frame_ids':
                torch.arange(frame_st_id, frame_st_id + object_model_input.shape[2], device=self.device),
            }

        if arm_model_input is not None:
            input_dict['arm_res_lst'] = {
                'latents':
                arm_model_input,
                'noisy_latents':
                arm_model_input,
                'timesteps':
                torch.zeros([arm_model_input.shape[2]],
                            dtype=torch.float32,
                            device=self.device),
                'grid_id':
                get_mesh_id(arm_model_input.shape[-3] // patch_size[0],
                            arm_model_input.shape[-2] // patch_size[1],
                            arm_model_input.shape[-1] // patch_size[2], 0,
                            1, frame_st_id).to(self.device),
                'text_emb':
                self.prompt_embeds.to(self.dtype).clone(),
                'frame_ids':
                torch.arange(frame_st_id, frame_st_id + arm_model_input.shape[2], device=self.device),
            }

        if action_model_input is not None:
            input_dict['action_res_lst'] = {
                'noisy_latents':
                action_model_input,
                'timesteps':
                torch.ones([action_model_input.shape[2]],
                           dtype=torch.float32,
                           device=self.device) * action_t,
                'grid_id':
                get_mesh_id(action_model_input.shape[-3],
                            action_model_input.shape[-2],
                            action_model_input.shape[-1],
                            1,
                            1,
                            frame_st_id,
                            action=True).to(self.device),
                'text_emb':
                self.prompt_embeds.to(self.dtype).clone(),
            }

            if action_cond is not None:
                input_dict['action_res_lst'][
                    'noisy_latents'][:, :, 0:1] = action_cond[:, :, 0:1]
                input_dict['action_res_lst']['timesteps'][0:1] *= 0
            input_dict['action_res_lst']['noisy_latents'][:, ~self.
                                                          action_mask] *= 0
        return input_dict

    def _encode_object_obs(self, obs):
        object_rgb = obs.get('object_rgb_high', None)
        if object_rgb is None:
            return None, None, None
        if isinstance(object_rgb, list):
            frames = [np.asarray(frame) for frame in object_rgb]
        else:
            frames = [np.asarray(frame) for frame in object_rgb]
        video = torch.from_numpy(np.stack(frames)).float().permute(3, 0, 1, 2)
        video = F.interpolate(video,
                              size=(self.height, self.width),
                              mode='bilinear',
                              align_corners=False).unsqueeze(0)
        video = video / 255.0 * 2.0 - 1.0
        mu_norm = self._encode_video_with_vae(video)
        num_latent_frames = mu_norm.shape[2]
        visibility = obs.get('object_visibility', torch.ones(len(frames)))
        confidence = obs.get('object_confidence', torch.ones(len(frames)))
        visibility = self._align_object_signal_to_latent_frames(
            visibility,
            num_raw_frames=len(frames),
            num_latent_frames=num_latent_frames,
            device=self.device,
        )
        confidence = self._align_object_signal_to_latent_frames(
            confidence,
            num_raw_frames=len(frames),
            num_latent_frames=num_latent_frames,
            device=self.device,
        )
        return mu_norm, visibility, confidence

    def _encode_arm_obs(self, obs):
        arm_rgb = obs.get('arm_rgb_high', None)
        if arm_rgb is None:
            return None
        if isinstance(arm_rgb, list):
            frames = [np.asarray(frame) for frame in arm_rgb]
        else:
            frames = [np.asarray(frame) for frame in arm_rgb]
        video = torch.from_numpy(np.stack(frames)).float().permute(3, 0, 1, 2)
        video = F.interpolate(video,
                              size=(self.height, self.width),
                              mode='bilinear',
                              align_corners=False).unsqueeze(0)
        video = video / 255.0 * 2.0 - 1.0
        return self._encode_video_with_vae(video)

    def _encode_obs(self, obs):
        images = obs['obs']
        if not isinstance(images, list):
            images = [images]
        if len(images) < 1:
            return None
        videos = []
        for k_i, k in enumerate(self.job_config.obs_cam_keys):
            if self.env_type == 'robotwin_tshape':
                if k_i == 0:  # camera high
                    height_i, width_i = self.height, self.width
                else:
                    height_i, width_i = self.height // 2, self.width // 2
            else:
                height_i, width_i = self.height, self.width

            history_video_k = torch.from_numpy(
                np.stack([each[k]
                          for each in images])).float().permute(3, 0, 1, 2)
            history_video_k = F.interpolate(history_video_k,
                                            size=(height_i, width_i),
                                            mode='bilinear',
                                            align_corners=False).unsqueeze(0)
            videos.append(history_video_k)

        if self.env_type == 'robotwin_tshape':
            videos_high = videos[0] / 255.0 * 2.0 - 1.0
            videos_left_and_right = torch.cat(videos[1:],
                                              dim=0) / 255.0 * 2.0 - 1.0
            enc_out_high = self._encode_video_with_vae(videos_high)
            vae_device = next(self.vae.parameters()).device
            posterior = self.vae_half.encode(
                videos_left_and_right.to(vae_device).to(self.dtype),
                return_dict=False,
            )[0]
            mu_left_and_right = posterior.mode()
            latents_mean = torch.tensor(self.vae_half.config.latents_mean).to(mu_left_and_right.device)
            latents_std = torch.tensor(self.vae_half.config.latents_std).to(mu_left_and_right.device)
            enc_out_left_and_right = self.normalize_latents(
                mu_left_and_right,
                latents_mean,
                1.0 / latents_std,
            ).to(self.device)
            video_latent = torch.cat([
                torch.cat(enc_out_left_and_right.split(1, dim=0), dim=-1),
                enc_out_high
            ], dim=-2)
        else:
            videos = torch.cat(videos, dim=0) / 255.0 * 2.0 - 1.0
            mu_norm = self._encode_video_with_vae(videos)
            video_latent = torch.cat(mu_norm.split(1, dim=0), dim=-1)
        return video_latent.to(self.device)

    def _reset(self, prompt=None):
        logger.info('Reset.')
        self.use_cfg = (self.job_config.guidance_scale > 1) or (self.job_config.action_guidance_scale > 1)
        #### Reset all parameters
        self.frame_st_id = 0
        self.init_latent = None
        #### clean vae and transformer cache
        self.transformer.clear_cache(self.cache_name)
        self.streaming_vae.clear_cache()

        self.action_per_frame = self.job_config.action_per_frame
        self.height, self.width = self.job_config.height, self.job_config.width

        if self.env_type == 'robotwin_tshape':
            self.latent_height, self.latent_width = (
                (self.height // 16) * 3) // 2, self.width // 16
            self.streaming_vae_half.clear_cache()
        else:
            self.latent_height, self.latent_width = self.height // 16, self.width // 16 * len(
                self.job_config.obs_cam_keys)

        patch_size = self.job_config.patch_size
        latent_token_per_chunk = (self.job_config.frame_chunk_size *
                                  self.latent_height * self.latent_width) // (
                                      patch_size[0] * patch_size[1] *
                                      patch_size[2])
        object_token_per_chunk = self.job_config.frame_chunk_size * 80
        arm_token_per_chunk = self.job_config.frame_chunk_size * 80
        action_token_per_chunk = self.job_config.frame_chunk_size * self.action_per_frame
        self.transformer.create_empty_cache(self.cache_name,
                                            self.job_config.attn_window,
                                            latent_token_per_chunk,
                                            action_token_per_chunk,
                                            dtype=self.dtype,
                                            device=self.device,
                                            batch_size = 2 if self.use_cfg else 1,
                                            object_token_per_chunk=object_token_per_chunk,
                                            arm_token_per_chunk=arm_token_per_chunk,
                                            )

        self.action_mask = torch.zeros([self.job_config.action_dim]).bool()
        self.action_mask[self.job_config.used_action_channel_ids] = True

        self.actions_q01 = torch.tensor(self.job_config.norm_stat['q01'],
                                        dtype=torch.float32).reshape(-1, 1, 1)
        self.actions_q99 = torch.tensor(self.job_config.norm_stat['q99'],
                                        dtype=torch.float32).reshape(-1, 1, 1)
        self.action_norm_method = self.job_config.action_norm_method

        ##### get prompt
        if prompt is None:
            self.prompt_embeds = self.negative_prompt_embeds = None
        else:
            self.prompt_embeds, self.negative_prompt_embeds = self.encode_prompt(
                prompt=prompt,
                negative_prompt=None,
                do_classifier_free_guidance=self.job_config.guidance_scale > 1,
                num_videos_per_prompt=1,
                prompt_embeds=None,
                negative_prompt_embeds=None,
                max_sequence_length=512,
                device=self.device,
                dtype=self.dtype,
            )

        self.exp_name = f"{prompt}_{time.strftime('%Y%m%d_%H%M%S')}" if prompt else "default"
        self.exp_save_root = os.path.join(self.save_root, 'real', self.exp_name)
        os.makedirs(self.exp_save_root, exist_ok=True)
        torch.cuda.empty_cache()

    def _infer(self, obs, frame_st_id=0):
        frame_chunk_size = self.job_config.frame_chunk_size
        if frame_st_id == 0:
            init_latent = self._encode_obs(obs)
            self.init_latent = init_latent

        latents = torch.randn(1,
                              48,
                              frame_chunk_size,
                              self.latent_height,
                              self.latent_width,
                              device=self.device,
                              dtype=self.dtype)
        actions = torch.randn(1,
                              self.job_config.action_dim,
                              frame_chunk_size,
                              self.action_per_frame,
                              1,
                              device=self.device,
                              dtype=self.dtype)

        video_inference_step = self.job_config.num_inference_steps
        action_inference_step = self.job_config.action_num_inference_steps
        video_step = self.job_config.video_exec_step

        self.scheduler.set_timesteps(video_inference_step)
        self.action_scheduler.set_timesteps(action_inference_step)
        timesteps = self.scheduler.timesteps
        action_timesteps = self.action_scheduler.timesteps

        timesteps = F.pad(timesteps, (0, 1), mode='constant', value=0)

        if video_step != -1:
            timesteps = timesteps[:video_step]

        action_timesteps = F.pad(
            action_timesteps,
            (0,
             1),  # pad 1 element at the end (right side) of the last dimension
            mode='constant',
            value=0)

        with (
                torch.no_grad(),
        ):
            # 1. Video Generation Loop
            for i, t in enumerate(tqdm(timesteps)):
                last_step = i == len(timesteps) - 1
                latent_cond = init_latent[:, :, 0:1].to(
                    self.dtype) if frame_st_id == 0 else None
                input_dict = self._prepare_latent_input(
                    latents,
                    None,
                    latent_t=t,
                    action_t=t,
                    latent_cond=latent_cond,
                    action_cond=None,
                    frame_st_id=frame_st_id)

                video_noise_pred = self.transformer(
                    self._repeat_input_for_cfg(input_dict['latent_res_lst']),
                    update_cache=1 if last_step else 0,
                    cache_name=self.cache_name,
                    action_mode=False)

                if not last_step or video_step != -1:
                    video_noise_pred = data_seq_to_patch(
                        self.job_config.patch_size, video_noise_pred,
                        frame_chunk_size, self.latent_height,
                        self.latent_width, batch_size=2 if self.use_cfg else 1)
                    if self.job_config.guidance_scale > 1:
                        video_noise_pred = video_noise_pred[1:] + self.job_config.guidance_scale * (video_noise_pred[:1] - video_noise_pred[1:])
                    else:
                        video_noise_pred = video_noise_pred[:1]
                    latents = self.scheduler.step(video_noise_pred,
                                                  t,
                                                  latents,
                                                  return_dict=False)

                latents[:, :, 0:1] = latent_cond if frame_st_id == 0 else latents[:, :, 0:1]

            for i, t in enumerate(tqdm(action_timesteps)):
                last_step = i == len(action_timesteps) - 1
                action_cond = self._get_initial_action_cond(obs).to(
                    device=self.device,
                    dtype=self.dtype,
                ) if frame_st_id == 0 else None

                input_dict = self._prepare_latent_input(
                    None,
                    actions,
                    latent_t=t,
                    action_t=t,
                    latent_cond=None,
                    action_cond=action_cond,
                    frame_st_id=frame_st_id)
                action_noise_pred = self.transformer(
                    self._repeat_input_for_cfg(input_dict['action_res_lst']),
                    update_cache=1 if last_step else 0,
                    cache_name=self.cache_name,
                    action_mode=True)

                if not last_step:
                    action_noise_pred = rearrange(action_noise_pred,
                                                  'b (f n) c -> b c f n 1',
                                                  f=frame_chunk_size)
                    if self.job_config.action_guidance_scale > 1:
                        action_noise_pred = action_noise_pred[1:] + self.job_config.action_guidance_scale * (action_noise_pred[:1] - action_noise_pred[1:])
                    else:
                        action_noise_pred = action_noise_pred[:1]
                    actions = self.action_scheduler.step(action_noise_pred,
                                                         t,
                                                         actions,
                                                         return_dict=False)

                actions[:, :, 0:1] = action_cond if frame_st_id == 0 else actions[:, :, 0:1]

        actions[:, ~self.action_mask] *= 0

        save_async(latents, os.path.join(self.exp_save_root, f'latents_{frame_st_id}.pt'))
        save_async(actions, os.path.join(self.exp_save_root, f'actions_{frame_st_id}.pt'))

        actions = self.postprocess_action(actions)
        torch.cuda.empty_cache()
        return actions, latents

    def _compute_kv_cache(self, obs):
        ### optional async save obs for debug
        self.transformer.clear_pred_cache(self.cache_name)
        save_async(obs['obs'], os.path.join(self.exp_save_root, f'obs_data_{self.frame_st_id}.pt'))
        latent_model_input = self._encode_obs(obs)
        object_model_input, object_visibility, object_confidence = self._encode_object_obs(obs)
        arm_model_input = self._encode_arm_obs(obs)
        if self.frame_st_id == 0:
            latent_model_input = torch.cat(
                [self.init_latent, latent_model_input],
                dim=2) if latent_model_input is not None else self.init_latent

        action_model_input = self.preprocess_action(obs['state'])
        ref_tensor = latent_model_input if latent_model_input is not None else object_model_input
        if ref_tensor is None:
            ref_tensor = arm_model_input
        action_model_input = action_model_input.to(ref_tensor)
        logger.info(
            f"get KV cache obs: {latent_model_input.shape} {action_model_input.shape}"
        )
        input_dict = self._prepare_latent_input(latent_model_input,
                                                action_model_input,
                                                object_model_input=object_model_input,
                                                object_visibility=object_visibility,
                                                object_confidence=object_confidence,
                                                arm_model_input=arm_model_input,
                                                frame_st_id=self.frame_st_id)

        with (
                torch.no_grad(),
        ):
            self.transformer(self._repeat_input_for_cfg(input_dict['latent_res_lst']),
                             update_cache=2,
                             cache_name=self.cache_name,
                             action_mode=False)
            if 'object_res_lst' in input_dict:
                self.transformer(self._repeat_input_for_cfg(input_dict['object_res_lst']),
                                 update_cache=2,
                                 cache_name=self.cache_name,
                                 object_mode=True)
            if 'arm_res_lst' in input_dict:
                self.transformer(self._repeat_input_for_cfg(input_dict['arm_res_lst']),
                                 update_cache=2,
                                 cache_name=self.cache_name,
                                 arm_mode=True)

            self.transformer(self._repeat_input_for_cfg(input_dict['action_res_lst']),
                             update_cache=2,
                             cache_name=self.cache_name,
                             action_mode=True)
        torch.cuda.empty_cache()
        self.frame_st_id += latent_model_input.shape[2]

    @torch.no_grad()
    def infer(self, obs):
        reset = obs.get('reset', False)
        prompt = obs.get('prompt', None)
        compute_kv_cache = obs.get('compute_kv_cache', False)

        if reset:
            logger.info(f"******************* Reset server ******************")
            self._reset(prompt=prompt)
            return dict()
        elif compute_kv_cache:
            logger.info(
                f"################# Compute KV Cache #################")
            self._compute_kv_cache(obs)
            return dict()
        else:
            logger.info(f"################# Infer One Chunk #################")
            action, _ = self._infer(obs, frame_st_id=self.frame_st_id)
            return dict(action=action)
    
    @torch.no_grad()
    def decode_one_video(self, latents, output_type):
        if self.enable_offload:
            self.vae = self.vae.to(latents.device).to(self.dtype)
        if not hasattr(self, "video_processor"):
            self.video_processor = VideoProcessor(vae_scale_factor=1)
        latents = latents.to(self.vae.dtype)
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
            latents.device, latents.dtype
        )
        latents = latents / latents_std + latents_mean
        video = self.vae.decode(latents, return_dict=False)[0]
        video = video.detach()
        video = self.video_processor.postprocess_video(video, output_type=output_type)
        return video
    
    def load_init_obs(self):
        imf_dict = {v: np.array(Image.open(os.path.join(self.job_config.input_img_path, f"{v}.png")).convert("RGB")) for v in self.job_config.obs_cam_keys}
        init_obs = {}
        init_obs['obs'] = [imf_dict]
        return init_obs
    
    @torch.no_grad()
    def generate(self):
        self.video_processor = VideoProcessor(vae_scale_factor=1)
        self._reset(self.job_config.prompt)
        init_obs = self.load_init_obs()
        pred_latent_lst = []
        pred_action_lst = []
        for chunk_id in range(self.job_config.num_chunks_to_infer):
            actions, latents = self._infer(init_obs, frame_st_id=(chunk_id * self.job_config.frame_chunk_size))
            actions = torch.from_numpy(actions)
            pred_latent_lst.append(latents)
            pred_action_lst.append(actions)
        pred_latent = torch.cat(pred_latent_lst, dim=2)
        pred_action = torch.cat(pred_action_lst, dim=1).flatten(1)
        self.transformer.clear_cache(self.cache_name)
        self.streaming_vae.clear_cache()
        if self.streaming_vae_half:
            self.streaming_vae_half.clear_cache()
        del self.transformer
        del self.streaming_vae_half
        del self.text_encoder
        torch.cuda.empty_cache()
        
        # Move VAE to GPU for decoding
        if self.enable_offload:
            self.vae = self.vae.to(self.device).to(self.dtype)
        
        decoded_video = self.decode_one_video(pred_latent, 'np')[0]
        _save_video_artifacts(decoded_video, self.save_root, fps=10)


def _is_placeholder_pretrained_root(path_value):
    return path_value in {None, "", "/path/to/pretrained/model"}


def _validate_pretrained_root(pretrained_root):
    required_paths = [
        "vae/config.json",
        "tokenizer/tokenizer.json",
        "text_encoder/config.json",
        "transformer/config.json",
    ]
    missing = [
        rel_path for rel_path in required_paths
        if not os.path.exists(os.path.join(pretrained_root, rel_path))
    ]
    return missing


def _resolve_pretrained_root(args, config):
    cli_root = args.pretrained_root
    env_root = os.getenv("WAN22_PRETRAINED_MODEL_NAME_OR_PATH")
    config_root = getattr(config, "wan22_pretrained_model_name_or_path", None)
    repo_ckpt_root = str(Path(__file__).resolve().parent.parent / "ckpt")

    candidate_roots = []
    if cli_root:
        candidate_roots.append(("cli", cli_root))
    if env_root:
        candidate_roots.append(("env", env_root))
    if not _is_placeholder_pretrained_root(config_root):
        candidate_roots.append(("config", config_root))
    candidate_roots.append(("repo_default", repo_ckpt_root))

    checked = []
    for source, root in candidate_roots:
        root = os.path.abspath(root)
        missing = _validate_pretrained_root(root)
        checked.append((source, root, missing))
        if not missing:
            return root

    details = "; ".join(
        f"{source}={root} missing[{', '.join(missing)}]"
        for source, root, missing in checked
    )
    raise FileNotFoundError(
        "Unable to resolve a valid pretrained model root. "
        "Provide --pretrained-root or set WAN22_PRETRAINED_MODEL_NAME_OR_PATH. "
        f"Checked: {details}"
    )

def run(args):    
    
    config = VA_CONFIGS[args.config_name]
    port = config.port if args.port is None else args.port
    if args.save_root is not None:
        config.save_root = args.save_root
    config.wan22_pretrained_model_name_or_path = _resolve_pretrained_root(args, config)
    rank = int(os.getenv("RANK", 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    init_distributed(world_size, local_rank, rank)
    config.rank = rank
    config.local_rank = local_rank
    config.world_size = world_size
    model = VA_Server(config)
    if config.infer_mode == 'i2va':
        logger.info(f"******************************USE I2AV mode******************************")
        model.generate()
    elif config.infer_mode == 'server':
        logger.info(f"******************************USE Server mode******************************")
        run_async_server_mode(model, local_rank, config.host, port)
    else:
        raise ValueError(f"Unknown infer mode: {config.infer_mode}")

def main():
    """
    TODO
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config-name",
        type=str,
        required=False,
        default='robotwin',
        help="config name.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help='(start) port'
    )
    parser.add_argument(
        "--save_root",
        type=str,
        default=None,
        help='save root'
    )
    parser.add_argument(
        "--pretrained-root",
        type=str,
        default=None,
        help="Path to the pretrained model root that contains vae/tokenizer/text_encoder/transformer.",
    )
    args = parser.parse_args()
    run(args)
    logger.info("Finish all process!!!!!!!!!!!!")


if __name__ == "__main__":
    init_logger()
    main()
