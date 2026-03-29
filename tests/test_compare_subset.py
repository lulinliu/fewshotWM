import csv
import tempfile
import unittest
from pathlib import Path


class CompareSubsetTests(unittest.TestCase):
    def test_selects_first_n_rows_and_preserves_columns(self):
        from propose.compare_subset import load_compare_rows, select_compare_subset, write_compare_subset

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_csv = root / "results.csv"
            output_csv = root / "subset.csv"

            with input_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["episode", "episode_file", "better_view", "confidence"],
                )
                writer.writeheader()
                for idx in range(5):
                    writer.writerow(
                        {
                            "episode": str(5000 + idx),
                            "episode_file": f"{5000 + idx}.mp4",
                            "better_view": "exterior_1_left",
                            "confidence": f"0.{idx}",
                        }
                    )

            rows = load_compare_rows(input_csv)
            subset = select_compare_subset(rows, num_episodes=3, sample_mode="first", seed=0)
            write_compare_subset(output_csv, subset)

            with output_csv.open("r", encoding="utf-8") as f:
                written = list(csv.DictReader(f))
            self.assertEqual([row["episode"] for row in written], ["5000", "5001", "5002"])
            self.assertEqual(
                list(written[0].keys()),
                ["episode", "episode_file", "better_view", "confidence"],
            )


if __name__ == "__main__":
    unittest.main()
