#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from propose.compare_subset import load_compare_rows, select_compare_subset, write_compare_subset
except ImportError:
    from compare_subset import load_compare_rows, select_compare_subset, write_compare_subset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create a reusable compare-results subset csv.")
    p.add_argument("--input-csv", required=True)
    p.add_argument("--output-csv", required=True)
    p.add_argument("--num-episodes", type=int, default=3000)
    p.add_argument("--sample-mode", choices=["first", "random"], default="first")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    input_csv = Path(args.input_csv)
    output_csv = Path(args.output_csv)
    rows = load_compare_rows(input_csv)
    subset = select_compare_subset(rows, args.num_episodes, args.sample_mode, args.seed)
    write_compare_subset(output_csv, subset)

    summary = {
        "input_csv": str(input_csv),
        "output_csv": str(output_csv),
        "num_input_rows": len(rows),
        "num_output_rows": len(subset),
        "sample_mode": args.sample_mode,
        "seed": args.seed,
    }
    summary_path = output_csv.with_suffix(".summary.json")
    selected_path = output_csv.with_suffix(".episodes.txt")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    selected_path.write_text("\n".join(row.get("episode", "") for row in subset) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
