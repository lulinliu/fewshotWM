from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
from pathlib import Path


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _replace_episode_index_in_name(name: str, old_index: int, new_index: int) -> str:
    old_prefix = f"episode_{old_index:06d}"
    new_prefix = f"episode_{new_index:06d}"
    if not name.startswith(old_prefix):
        raise ValueError(f"Unexpected file name {name}, expected prefix {old_prefix}")
    return new_prefix + name[len(old_prefix) :]


def _collect_kept_rows(shard_root: Path, min_length: int) -> tuple[list[tuple[int, dict, dict]], dict]:
    meta_dir = shard_root / "meta"
    episodes = _read_jsonl(meta_dir / "episodes.jsonl")
    object_rows = _read_jsonl(meta_dir / "object_condition.jsonl")
    info = json.loads((meta_dir / "info.json").read_text(encoding="utf-8"))
    if len(episodes) != len(object_rows):
        raise ValueError(f"Mismatched metadata counts in {shard_root}")

    kept: list[tuple[int, dict, dict]] = []
    for old_index, (episode_row, object_row) in enumerate(zip(episodes, object_rows)):
        length = int(episode_row["length"])
        if length < min_length:
            continue
        kept.append((old_index, episode_row, object_row))
    return kept, info


def _rewrite_tasks(kept_episode_rows: list[dict]) -> tuple[list[dict], dict[str, int]]:
    task_to_index: dict[str, int] = {}
    rows: list[dict] = []
    for episode_row in kept_episode_rows:
        for task in episode_row.get("tasks", []):
            task = str(task)
            if task in task_to_index:
                continue
            task_to_index[task] = len(task_to_index)
            rows.append({"task_index": task_to_index[task], "task": task})
    return rows, task_to_index


def _rewrite_episode_stats(
    source_stats_rows: list[dict],
    kept: list[tuple[int, dict, dict]],
    task_to_index: dict[str, int],
) -> list[dict]:
    source_map = {int(row["episode_index"]): row for row in source_stats_rows}
    out: list[dict] = []
    for new_index, (old_index, episode_row, _) in enumerate(kept):
        if old_index not in source_map:
            continue
        row = json.loads(json.dumps(source_map[old_index]))
        row["episode_index"] = new_index
        stats = row.get("stats", {})
        if "episode_index" in stats:
            count = stats["episode_index"].get("count", [1])
            stats["episode_index"] = {
                "min": [new_index],
                "max": [new_index],
                "mean": [float(new_index)],
                "std": [0.0],
                "count": count,
            }
        first_task = str((episode_row.get("tasks") or [""])[0])
        if "task_index" in stats and first_task in task_to_index:
            task_index = task_to_index[first_task]
            count = stats["task_index"].get("count", [1])
            stats["task_index"] = {
                "min": [task_index],
                "max": [task_index],
                "mean": [float(task_index)],
                "std": [0.0],
                "count": count,
            }
        row["stats"] = stats
        out.append(row)
    return out


def _discover_feature_dirs(root: Path, top_level: str) -> list[str]:
    base = root / top_level
    if not base.exists():
        return []
    out: list[str] = []
    for chunk_dir in sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith("chunk-")):
        for feature_dir in sorted(p for p in chunk_dir.iterdir() if p.is_dir()):
            if feature_dir.name not in out:
                out.append(feature_dir.name)
    return out


def _rewrite_info(info: dict, kept_episode_rows: list[dict], num_video_keys: int) -> dict:
    total_episodes = len(kept_episode_rows)
    total_frames = sum(int(row["length"]) for row in kept_episode_rows)
    tasks = {
        str(task).strip()
        for row in kept_episode_rows
        for task in row.get("tasks", [])
        if str(task).strip()
    }
    chunks_size = int(info.get("chunks_size", 1000))
    total_chunks = max(1, math.ceil(total_episodes / chunks_size)) if total_episodes else 0
    new_info = dict(info)
    new_info["total_episodes"] = total_episodes
    new_info["total_frames"] = total_frames
    new_info["total_tasks"] = len(tasks)
    new_info["total_videos"] = total_episodes * num_video_keys
    new_info["total_chunks"] = total_chunks
    new_info["splits"] = {"train": f"0:{total_episodes}"}
    return new_info


def materialize_clean_dataset(source_root: Path, output_root: Path, min_length: int = 8) -> dict:
    source_root = Path(source_root)
    output_root = Path(output_root)
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")

    output_root.mkdir(parents=True, exist_ok=False)
    manifest_rows: list[dict] = []
    total_removed = 0
    total_kept = 0

    for shard_root in sorted(p for p in source_root.iterdir() if p.is_dir() and p.name.startswith("shard-")):
        kept, info = _collect_kept_rows(shard_root, min_length=min_length)
        total_removed += int(info["total_episodes"]) - len(kept)
        total_kept += len(kept)

        target_shard = output_root / shard_root.name
        meta_dir = target_shard / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        for maybe_file in ["empty_emb.pt"]:
            src = shard_root / maybe_file
            if src.exists():
                _link_or_copy(src, target_shard / maybe_file)

        video_keys = _discover_feature_dirs(shard_root, "videos")
        latent_keys = _discover_feature_dirs(shard_root, "latents")

        new_episode_rows: list[dict] = []
        new_object_rows: list[dict] = []

        chunks_size = int(info.get("chunks_size", 1000))

        for new_index, (old_index, episode_row, object_row) in enumerate(kept):
            old_chunk = old_index // chunks_size
            new_chunk = new_index // chunks_size

            episode_copy = json.loads(json.dumps(episode_row))
            object_copy = json.loads(json.dumps(object_row))
            episode_copy["episode_index"] = new_index
            object_copy["episode_index"] = new_index
            new_episode_rows.append(episode_copy)
            new_object_rows.append(object_copy)

            manifest_rows.append(
                {
                    "shard": shard_root.name,
                    "old_episode_index": old_index,
                    "new_episode_index": new_index,
                    "length": int(episode_row["length"]),
                    "task": (episode_row.get("tasks") or [""])[0],
                }
            )

            src_parquet = shard_root / "data" / f"chunk-{old_chunk:03d}" / f"episode_{old_index:06d}.parquet"
            dst_parquet = target_shard / "data" / f"chunk-{new_chunk:03d}" / f"episode_{new_index:06d}.parquet"
            _link_or_copy(src_parquet, dst_parquet)

            for key in video_keys:
                src_video = shard_root / "videos" / f"chunk-{old_chunk:03d}" / key / f"episode_{old_index:06d}.mp4"
                dst_video = target_shard / "videos" / f"chunk-{new_chunk:03d}" / key / f"episode_{new_index:06d}.mp4"
                _link_or_copy(src_video, dst_video)

            for key in latent_keys:
                src_latent_dir = shard_root / "latents" / f"chunk-{old_chunk:03d}" / key
                pattern = f"episode_{old_index:06d}_*.pth"
                matches = sorted(src_latent_dir.glob(pattern))
                if not matches:
                    raise FileNotFoundError(f"Missing latent payload for {shard_root.name} episode {old_index} key {key}")
                for src_latent in matches:
                    dst_name = _replace_episode_index_in_name(src_latent.name, old_index, new_index)
                    dst_latent = target_shard / "latents" / f"chunk-{new_chunk:03d}" / key / dst_name
                    _link_or_copy(src_latent, dst_latent)

        new_info = _rewrite_info(info, new_episode_rows, len(video_keys))
        tasks_rows, task_to_index = _rewrite_tasks(new_episode_rows)
        source_stats_path = shard_root / "meta" / "episodes_stats.jsonl"
        source_stats_rows = _read_jsonl(source_stats_path) if source_stats_path.exists() else []
        stats_rows = _rewrite_episode_stats(source_stats_rows, kept, task_to_index)
        (meta_dir / "info.json").write_text(json.dumps(new_info, indent=2) + "\n", encoding="utf-8")
        _write_jsonl(meta_dir / "episodes.jsonl", new_episode_rows)
        _write_jsonl(meta_dir / "object_condition.jsonl", new_object_rows)
        _write_jsonl(meta_dir / "tasks.jsonl", tasks_rows)
        if stats_rows:
            _write_jsonl(meta_dir / "episodes_stats.jsonl", stats_rows)

    summary = {
        "source_root": str(source_root),
        "output_root": str(output_root),
        "min_length": min_length,
        "kept_episodes": total_kept,
        "removed_episodes": total_removed,
        "shards": len(list(output_root.glob("shard-*"))),
    }
    (output_root / "clean_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (output_root / "clean_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["shard", "old_episode_index", "new_episode_index", "length", "task"])
        writer.writeheader()
        writer.writerows(manifest_rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a cleaned LeRobot latent dataset by removing short episodes.")
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--min-length", type=int, default=8)
    args = parser.parse_args()

    summary = materialize_clean_dataset(args.source_root, args.output_root, min_length=args.min_length)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
