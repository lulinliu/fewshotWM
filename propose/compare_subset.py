from __future__ import annotations

import csv
import random
from pathlib import Path


def load_compare_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No rows in compare csv: {csv_path}")
    return rows


def select_compare_subset(
    rows: list[dict[str, str]],
    num_episodes: int,
    sample_mode: str = "first",
    seed: int = 0,
) -> list[dict[str, str]]:
    if num_episodes <= 0:
        raise ValueError("--num-episodes must be > 0")
    if num_episodes > len(rows):
        raise ValueError(f"Requested {num_episodes} rows but compare csv only has {len(rows)} rows")
    if sample_mode == "first":
        return rows[:num_episodes]
    if sample_mode != "random":
        raise ValueError(f"Unsupported sample mode: {sample_mode}")
    rng = random.Random(seed)
    idxs = sorted(rng.sample(range(len(rows)), num_episodes))
    return [rows[idx] for idx in idxs]


def write_compare_subset(output_csv: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty compare subset")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
