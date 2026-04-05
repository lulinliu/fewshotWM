from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import av
import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[2]))


def _install_flash_attn_stub() -> Path:
    stub_root = Path(tempfile.mkdtemp(prefix="wanva_flash_attn_stub_"))
    stub_pkg = stub_root / "flash_attn"
    stub_pkg.mkdir(parents=True, exist_ok=True)
    (stub_pkg / "__init__.py").write_text(
        "flash_attn_func = None\nflash_attn_varlen_func = None\n",
        encoding="utf-8",
    )
    (stub_pkg / "flash_attn_interface.py").write_text(
        "_wrapped_flash_attn_backward = None\n"
        "_wrapped_flash_attn_forward = None\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(stub_root))
    return stub_root


def _iter_segment_jobs(dataset_root: Path) -> list[dict]:
    episodes_path = dataset_root / "meta" / "episodes.jsonl"
    jobs = []
    with episodes_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            episode = json.loads(line)
            episode_index = int(episode["episode_index"])
            chunk_id = episode_index // 1000
            for segment in episode["action_config"]:
                jobs.append(
                    {
                        "episode_index": episode_index,
                        "chunk_id": chunk_id,
                        "start_frame": int(segment["start_frame"]),
                        "end_frame": int(segment["end_frame"]),
                        "text": segment.get("action_text", ""),
                    }
                )
    return jobs


def _select_segment_jobs(
    jobs: list[dict],
    shard_rank: int,
    shard_count: int,
    max_segments: int | None = None,
) -> list[dict]:
    selected = [job for job in jobs if job["episode_index"] % shard_count == shard_rank]
    if max_segments is not None:
        selected = selected[:max_segments]
    return selected


def _segment_output_path(
    dataset_root: Path,
    chunk_id: int,
    video_key: str,
    episode_index: int,
    start_frame: int,
    end_frame: int,
) -> Path:
    return (
        dataset_root
        / "latents"
        / f"chunk-{chunk_id:03d}"
        / video_key
        / f"episode_{episode_index:06d}_{start_frame}_{end_frame}.pth"
    )


def _prompt_clean(text: str) -> str:
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean

    return prompt_clean(text or "")


def _get_text_embedding(
    tokenizer,
    text_encoder,
    text: str,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    text = _prompt_clean(text)
    text_inputs = tokenizer(
        [text],
        padding="max_length",
        max_length=512,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    input_ids = text_inputs.input_ids.to(device)
    attention_mask = text_inputs.attention_mask.to(device)
    seq_lens = attention_mask.gt(0).sum(dim=1).long()
    with torch.no_grad():
        prompt_embeds = text_encoder(input_ids, attention_mask).last_hidden_state
    prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
    prompt_embeds = [emb[:seq_len] for emb, seq_len in zip(prompt_embeds, seq_lens)]
    prompt_embeds = torch.stack(
        [
            torch.cat([emb, emb.new_zeros(512 - emb.size(0), emb.size(1))], dim=0)
            for emb in prompt_embeds
        ],
        dim=0,
    )
    return prompt_embeds[0].cpu()


def _read_video(video_path: Path) -> np.ndarray:
    frames = []
    with av.open(str(video_path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    if not frames:
        raise RuntimeError(f"No frames found in {video_path}")
    return np.stack(frames)


def _normalize_latents(
    latents: torch.Tensor,
    latents_mean: torch.Tensor,
    latents_std: torch.Tensor,
) -> torch.Tensor:
    mean = latents_mean.view(1, -1, 1, 1, 1).to(device=latents.device)
    std = latents_std.view(1, -1, 1, 1, 1).to(device=latents.device)
    return ((latents.float() - mean) * std).to(latents)


def _build_latent_payload(
    normalized_mu: torch.Tensor,
    video_num_frames: int,
    video_height: int,
    video_width: int,
    text_emb: torch.Tensor,
    text: str,
    frame_ids: list[int],
    start_frame: int,
    end_frame: int,
    fps: int,
    ori_fps: int,
) -> dict:
    latent = (
        normalized_mu[0]
        .permute(1, 2, 3, 0)
        .reshape(-1, normalized_mu.shape[1])
        .to(torch.bfloat16)
        .cpu()
    )
    return {
        "latent": latent,
        "latent_num_frames": int(normalized_mu.shape[2]),
        "latent_height": int(normalized_mu.shape[3]),
        "latent_width": int(normalized_mu.shape[4]),
        "video_num_frames": int(video_num_frames),
        "video_height": int(video_height),
        "video_width": int(video_width),
        "text_emb": text_emb,
        "text": text,
        "frame_ids": frame_ids,
        "start_frame": int(start_frame),
        "end_frame": int(end_frame),
        "fps": int(fps),
        "ori_fps": int(ori_fps),
    }


def _build_object_frame_metadata(start_frame: int, latent_num_frames: int) -> tuple[list[int], list[int]]:
    frame_ids = list(range(latent_num_frames))
    source_frame_ids = [start_frame]
    for latent_idx in range(1, latent_num_frames):
        source_frame_ids.append(start_frame + 1 + (latent_idx - 1) * 4)
    return frame_ids, source_frame_ids


def _build_arm_frame_metadata(start_frame: int, latent_num_frames: int) -> tuple[list[int], list[int]]:
    return _build_object_frame_metadata(start_frame=start_frame, latent_num_frames=latent_num_frames)


def _encode_segment(
    vae,
    latents_mean: torch.Tensor,
    latents_std: torch.Tensor,
    frames: np.ndarray,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    video = torch.from_numpy(frames).permute(3, 0, 1, 2).unsqueeze(0)
    video = video.to(device=device, dtype=torch.float32)
    video = video / 255.0 * 2.0 - 1.0
    with torch.no_grad():
        posterior = vae.encode(video.to(dtype)).latent_dist
        mu = posterior.mean
    return _normalize_latents(mu, latents_mean, 1.0 / latents_std)


def extract_latents(
    dataset_root: Path,
    pretrained_root: Path,
    video_keys: list[str],
    shard_rank: int,
    shard_count: int,
    max_segments: int | None,
    device: str,
    dtype: torch.dtype,
) -> int:
    from wan_va.modules.utils import (
        load_text_encoder,
        load_tokenizer,
        load_vae,
    )

    _install_flash_attn_stub()
    tokenizer = load_tokenizer(pretrained_root / "tokenizer")
    text_encoder = load_text_encoder(pretrained_root / "text_encoder", dtype, device).eval()
    vae = load_vae(pretrained_root / "vae", dtype, device).eval()
    latents_mean = torch.tensor(vae.config.latents_mean, dtype=dtype, device=device)
    latents_std = torch.tensor(vae.config.latents_std, dtype=dtype, device=device)

    jobs = _select_segment_jobs(
        _iter_segment_jobs(dataset_root),
        shard_rank=shard_rank,
        shard_count=shard_count,
        max_segments=max_segments,
    )
    for job in jobs:
        text_emb = _get_text_embedding(tokenizer, text_encoder, job["text"], device, dtype)
        frame_ids = list(range(job["start_frame"], job["end_frame"]))
        for video_key in video_keys:
            video_path = (
                dataset_root
                / "videos"
                / f"chunk-{job['chunk_id']:03d}"
                / video_key
                / f"episode_{job['episode_index']:06d}.mp4"
            )
            frames = _read_video(video_path)
            segment_frames = frames[job["start_frame"] : job["end_frame"]]
            normalized_mu = _encode_segment(
                vae=vae,
                latents_mean=latents_mean,
                latents_std=latents_std,
                frames=segment_frames,
                device=device,
                dtype=dtype,
            )
            frame_ids = list(range(job["start_frame"], job["end_frame"]))
            payload = _build_latent_payload(
                normalized_mu=normalized_mu,
                video_num_frames=int(frames.shape[0]),
                video_height=int(frames.shape[1]),
                video_width=int(frames.shape[2]),
                text_emb=text_emb,
                text=job["text"],
                frame_ids=frame_ids,
                start_frame=job["start_frame"],
                end_frame=job["end_frame"],
                fps=5,
                ori_fps=5,
            )
            if video_key == "observation.images.object_rgb_high":
                object_frame_ids, source_frame_ids = _build_object_frame_metadata(
                    start_frame=job["start_frame"],
                    latent_num_frames=payload["latent_num_frames"],
                )
                payload["frame_ids"] = object_frame_ids
                payload["source_frame_ids"] = source_frame_ids
            elif video_key == "observation.images.arm_rgb_high":
                arm_frame_ids, source_frame_ids = _build_arm_frame_metadata(
                    start_frame=job["start_frame"],
                    latent_num_frames=payload["latent_num_frames"],
                )
                payload["frame_ids"] = arm_frame_ids
                payload["source_frame_ids"] = source_frame_ids
            out_path = _segment_output_path(
                dataset_root=dataset_root,
                chunk_id=job["chunk_id"],
                video_key=video_key,
                episode_index=job["episode_index"],
                start_frame=job["start_frame"],
                end_frame=job["end_frame"],
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, out_path)

    empty_emb = _get_text_embedding(tokenizer, text_encoder, "", device, dtype)
    torch.save(empty_emb, dataset_root / "empty_emb.pt")
    return len(jobs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--pretrained-root", type=Path, required=True)
    parser.add_argument(
        "--video-key",
        dest="video_keys",
        action="append",
        default=None,
    )
    parser.add_argument("--shard-rank", type=int, default=None)
    parser.add_argument("--shard-count", type=int, default=None)
    parser.add_argument("--max-segments", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    local_rank = int(os.getenv("SLURM_LOCALID", os.getenv("LOCAL_RANK", "0")))
    shard_rank = args.shard_rank if args.shard_rank is not None else int(
        os.getenv("SLURM_PROCID", os.getenv("RANK", "0"))
    )
    shard_count = args.shard_count if args.shard_count is not None else int(
        os.getenv("SLURM_NTASKS", os.getenv("WORLD_SIZE", "1"))
    )
    video_keys = args.video_keys or [
        "observation.images.cam_high",
        "observation.images.cam_wrist",
        "observation.images.object_rgb_high",
    ]
    device = args.device or f"cuda:{local_rank}"
    processed = extract_latents(
        dataset_root=args.dataset_root,
        pretrained_root=args.pretrained_root,
        video_keys=video_keys,
        shard_rank=shard_rank,
        shard_count=shard_count,
        max_segments=args.max_segments,
        device=device,
        dtype=torch.bfloat16,
    )
    print(
        f"Processed {processed} segments on shard {shard_rank}/{shard_count} using {device}"
    )


if __name__ == "__main__":
    main()
