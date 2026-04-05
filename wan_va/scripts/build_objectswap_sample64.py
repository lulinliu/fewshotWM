from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path


OBJECT_VIDEO_KEY = "observation.images.object_rgb_high"


def _normalize_tokens(text: str) -> set[str]:
    chars = [ch.lower() if ch.isalnum() else " " for ch in text]
    tokens = {tok for tok in "".join(chars).split() if tok}
    return tokens


def _semantic_distance(a: dict, b: dict) -> float:
    a_tokens = _normalize_tokens(
        f"{a.get('manipulated_target', '')} {a.get('sam_target', '')} {a.get('task', '')}"
    )
    b_tokens = _normalize_tokens(
        f"{b.get('manipulated_target', '')} {b.get('sam_target', '')} {b.get('task', '')}"
    )
    if not a_tokens and not b_tokens:
        return 0.0
    overlap = len(a_tokens & b_tokens)
    union = max(len(a_tokens | b_tokens), 1)
    return 1.0 - overlap / union


def _length_penalty(a: dict, b: dict) -> float:
    la = int(a["length"])
    lb = int(b["length"])
    return abs(la - lb) / max(la, lb, 1)


def _load_propose_map(propose_root: Path) -> dict[int, dict]:
    propose_map: dict[int, dict] = {}
    paths = sorted(propose_root.glob("results.rank*.jsonl"))
    if not paths:
        paths = sorted(propose_root.glob("results*.jsonl"))
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                try:
                    episode_id = int(row["episode"])
                except (KeyError, ValueError):
                    continue
                proposal = row.get("proposal", {})
                propose_map[episode_id] = {
                    "instruction": row.get("instruction", ""),
                    "manipulated_target": proposal.get("manipulated_target", ""),
                    "sam_target": proposal.get("sam_target", proposal.get("manipulated_target", "")),
                }
    return propose_map


def _load_jsonl_by_episode(path: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[int(row["episode_index"])] = row
    return rows


def _find_single_object_latent(sample_root: Path, shard: str, episode_index: int) -> Path:
    matches = sorted(
        (sample_root / shard / "latents" / "chunk-000" / OBJECT_VIDEO_KEY).glob(f"episode_{episode_index:06d}_*.pth")
    )
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 object latent for {shard}/episode_{episode_index:06d}, found {len(matches)}")
    return matches[0]


def build_manifest(sample_root: Path, propose_root: Path) -> list[dict]:
    propose_map = _load_propose_map(propose_root)
    rows: list[dict] = []
    for shard_dir in sorted(sample_root.glob("shard-*")):
        shard = shard_dir.name
        meta_dir = shard_dir / "meta"
        episodes = _load_jsonl_by_episode(meta_dir / "episodes.jsonl")
        object_meta = _load_jsonl_by_episode(meta_dir / "object_condition.jsonl")
        for episode_index, episode_row in sorted(episodes.items()):
            object_row = object_meta[episode_index]
            source_episode_id = int(object_row["source_episode_id"])
            propose_row = propose_map.get(source_episode_id, {})
            object_video_path = (
                shard_dir / "videos" / "chunk-000" / OBJECT_VIDEO_KEY / f"episode_{episode_index:06d}.mp4"
            )
            object_latent_path = _find_single_object_latent(sample_root, shard, episode_index)
            rows.append(
                {
                    "target_key": f"{shard}:{episode_index}",
                    "shard": shard,
                    "episode_index": episode_index,
                    "source_episode_id": source_episode_id,
                    "length": int(episode_row["length"]),
                    "object_view": object_row["object_view"],
                    "task": episode_row.get("tasks", [""])[0],
                    "action_text": episode_row.get("action_config", [{"action_text": ""}])[0].get("action_text", ""),
                    "manipulated_target": propose_row.get("manipulated_target", ""),
                    "sam_target": propose_row.get("sam_target", ""),
                    "instruction": propose_row.get("instruction", ""),
                    "object_video_relpath": str(object_video_path.relative_to(sample_root)),
                    "object_latent_relpath": str(object_latent_path.relative_to(sample_root)),
                    "object_meta": object_row,
                }
            )
    return rows


def _choose_shift(rows: list[dict], mode: str) -> int:
    assert mode in {"near", "far"}
    if len(rows) < 2:
        raise ValueError("Need at least 2 rows to build an internal swap")
    ordered = sorted(
        rows,
        key=lambda row: (
            row["manipulated_target"],
            row["sam_target"],
            row["task"],
            int(row["length"]),
            row["target_key"],
        ),
    )
    candidates: list[tuple[float, int]] = []
    for shift in range(1, len(ordered)):
        donors = ordered[shift:] + ordered[:shift]
        if any(
            tgt["target_key"] == donor["target_key"]
            or tgt["manipulated_target"] == donor["manipulated_target"]
            for tgt, donor in zip(ordered, donors)
        ):
            continue
        score = 0.0
        for tgt, donor in zip(ordered, donors):
            score += _semantic_distance(tgt, donor) + 0.15 * _length_penalty(tgt, donor)
        score /= len(ordered)
        candidates.append((score, shift))
    if not candidates:
        for shift in range(1, len(ordered)):
            donors = ordered[shift:] + ordered[:shift]
            if all(tgt["target_key"] != donor["target_key"] for tgt, donor in zip(ordered, donors)):
                return shift
        raise RuntimeError("Could not find a valid derangement for swap construction")
    if mode == "near":
        return min(candidates)[1]
    return max(candidates)[1]


def build_swap_pairs(manifest_rows: list[dict], mode: str) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in manifest_rows:
        grouped[row["object_view"]].append(row)

    pair_rows: list[dict] = []
    for object_view, rows in sorted(grouped.items()):
        ordered = sorted(
            rows,
            key=lambda row: (
                row["manipulated_target"],
                row["sam_target"],
                row["task"],
                int(row["length"]),
                row["target_key"],
            ),
        )
        shift = _choose_shift(rows, mode=mode)
        donors = ordered[shift:] + ordered[:shift]
        for target, donor in zip(ordered, donors):
            pair_rows.append(
                {
                    "mode": mode,
                    "target_key": target["target_key"],
                    "donor_key": donor["target_key"],
                    "target_shard": target["shard"],
                    "target_episode_index": target["episode_index"],
                    "donor_shard": donor["shard"],
                    "donor_episode_index": donor["episode_index"],
                    "target_source_episode_id": target["source_episode_id"],
                    "donor_source_episode_id": donor["source_episode_id"],
                    "target_object_view": target["object_view"],
                    "donor_object_view": donor["object_view"],
                    "target_task": target["task"],
                    "donor_task": donor["task"],
                    "target_manipulated_target": target["manipulated_target"],
                    "donor_manipulated_target": donor["manipulated_target"],
                    "target_sam_target": target["sam_target"],
                    "donor_sam_target": donor["sam_target"],
                    "target_object_video_relpath": target["object_video_relpath"],
                    "donor_object_video_relpath": donor["object_video_relpath"],
                    "target_object_latent_relpath": target["object_latent_relpath"],
                    "donor_object_latent_relpath": donor["object_latent_relpath"],
                    "semantic_distance": _semantic_distance(target, donor),
                    "length_penalty": _length_penalty(target, donor),
                    "donor_object_meta": json.dumps(donor["object_meta"]),
                }
            )
    pair_rows.sort(key=lambda row: (row["target_shard"], int(row["target_episode_index"])))
    return pair_rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def materialize_swapped_root(sample_root: Path, output_root: Path, pair_rows: list[dict], mode: str) -> None:
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    shutil.copytree(sample_root, output_root)
    pair_map = {row["target_key"]: row for row in pair_rows}

    for row in pair_rows:
        target_video = output_root / row["target_object_video_relpath"]
        donor_video = sample_root / row["donor_object_video_relpath"]
        shutil.copy2(donor_video, target_video)

        target_latent = output_root / row["target_object_latent_relpath"]
        donor_latent = sample_root / row["donor_object_latent_relpath"]
        shutil.copy2(donor_latent, target_latent)

    for shard_dir in sorted(output_root.glob("shard-*")):
        meta_dir = shard_dir / "meta"
        episodes_rows = []
        with (meta_dir / "episodes.jsonl").open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                episode_row = json.loads(line)
                key = f"{shard_dir.name}:{int(episode_row['episode_index'])}"
                pair_row = pair_map.get(key)
                if pair_row is not None:
                    donor_task = pair_row["donor_task"]
                    episode_row["tasks"] = [donor_task]
                    for seg in episode_row.get("action_config", []):
                        seg["action_text"] = donor_task
                    episode_row["object_view"] = pair_row["donor_object_view"]
                episodes_rows.append(episode_row)
        _write_jsonl(meta_dir / "episodes.jsonl", episodes_rows)

        object_rows = []
        with (meta_dir / "object_condition.jsonl").open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                object_row = json.loads(line)
                key = f"{shard_dir.name}:{int(object_row['episode_index'])}"
                pair_row = pair_map.get(key)
                if pair_row is not None:
                    donor_meta = json.loads(pair_row["donor_object_meta"])
                    donor_meta["episode_index"] = int(object_row["episode_index"])
                    object_row = donor_meta
                object_rows.append(object_row)
        _write_jsonl(meta_dir / "object_condition.jsonl", object_rows)

    summary = {
        "mode": mode,
        "source_root": str(sample_root),
        "output_root": str(output_root),
        "num_swaps": len(pair_rows),
    }
    (output_root / "swap_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (output_root / "swap_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pair_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pair_rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--propose-root", type=Path, required=True)
    parser.add_argument("--near-root", type=Path, default=None)
    parser.add_argument("--far-root", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = build_manifest(args.sample_root, args.propose_root)
    if args.near_root is not None:
        near_pairs = build_swap_pairs(manifest, mode="near")
        materialize_swapped_root(args.sample_root, args.near_root, near_pairs, mode="near")
    if args.far_root is not None:
        far_pairs = build_swap_pairs(manifest, mode="far")
        materialize_swapped_root(args.sample_root, args.far_root, far_pairs, mode="far")


if __name__ == "__main__":
    main()
