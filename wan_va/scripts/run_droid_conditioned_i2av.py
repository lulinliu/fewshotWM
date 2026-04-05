from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from wan_va.configs import VA_CONFIGS
from wan_va.distributed.util import init_distributed
from wan_va.utils import init_logger, logger
from wan_va.wan_va_server import VA_Server, _resolve_pretrained_root
from wan_va.scripts.droid_conditioned_i2av import (
    load_sample_episode_jobs,
    run_conditioned_episode,
    shard_episode_jobs,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", type=str, default="droid_i2av")
    parser.add_argument("--sample-root", type=str, default=None)
    parser.add_argument("--save-root", type=str, required=True)
    parser.add_argument("--pretrained-root", type=str, default=None)
    parser.add_argument("--episode-limit", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--state-source", type=str, choices=("predicted", "gt"), default="predicted")
    return parser.parse_args()


def main():
    args = parse_args()
    init_logger()
    config = VA_CONFIGS[args.config_name]
    config.save_root = args.save_root
    if args.sample_root is not None:
        config.sample_root = args.sample_root
    if args.episode_limit is not None:
        config.episode_limit = args.episode_limit
    if args.fps is not None:
        config.fps = args.fps
    config.wan22_pretrained_model_name_or_path = _resolve_pretrained_root(args, config)
    rank = int(os.getenv("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    init_distributed(world_size, local_rank, rank)
    config.rank = rank
    config.local_rank = local_rank
    config.world_size = world_size

    sample_root = Path(config.sample_root)
    save_root = Path(config.save_root)
    save_root.mkdir(parents=True, exist_ok=True)

    jobs = load_sample_episode_jobs(sample_root)
    if config.episode_limit is not None:
        jobs = jobs[: config.episode_limit]
    jobs = shard_episode_jobs(jobs, num_workers=args.num_workers, worker_index=args.worker_index)

    logger.info(
        f"Loaded {len(jobs)} sample episodes from {sample_root} "
        f"for worker {args.worker_index + 1}/{args.num_workers}"
    )
    model = VA_Server(config)

    rows = []
    for job in jobs:
        episode_save_root = save_root / job.shard / f"episode_{job.episode_index:06d}"
        row = run_conditioned_episode(
            model=model,
            job=job,
            save_root=episode_save_root,
            fps=config.fps,
            state_source=args.state_source,
        )
        rows.append(row)
        logger.info(f"Generated conditioned i2av for {job.shard}/episode_{job.episode_index:06d}")

    summary = {
        "sample_root": str(sample_root),
        "save_root": str(save_root),
        "worker_index": args.worker_index,
        "num_workers": args.num_workers,
        "num_jobs": len(rows),
        "num_ok": sum(1 for row in rows if row["status"] == "ok"),
        "num_error": sum(1 for row in rows if row["status"] != "ok"),
        "state_source": args.state_source,
    }
    (save_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (save_root / "results.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    with (save_root / "results.csv").open("w", newline="") as f:
        fieldnames = sorted({k for row in rows for k in row.keys()})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    logger.info(f"Conditioned i2av run complete: {summary}")


if __name__ == "__main__":
    main()
