import json
import tempfile
import unittest
from pathlib import Path


class DroidTaccDatasetTests(unittest.TestCase):
    def test_resolves_instruction_and_three_camera_paths_from_compare_row(self):
        from propose.droid_tacc_dataset import resolve_episode_from_compare_row

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            annotation_dir = root / "annotation" / "train"
            video_dir = root / "videos" / "train" / "5000"
            annotation_dir.mkdir(parents=True)
            video_dir.mkdir(parents=True)

            for name in ("0.mp4", "1.mp4", "2.mp4"):
                (video_dir / name).write_bytes(b"")

            payload = {
                "episode_id": 5000,
                "texts": ["Move the black tape to the left of the measuring tape farthest from you"],
                "videos": [
                    {"video_path": "videos/train/5000/0.mp4"},
                    {"video_path": "videos/train/5000/1.mp4"},
                    {"video_path": "videos/train/5000/2.mp4"},
                ],
            }
            (annotation_dir / "5000.json").write_text(json.dumps(payload), encoding="utf-8")

            episode = resolve_episode_from_compare_row(
                {"episode": "5000", "episode_file": "5000.mp4"},
                root,
            )

            self.assertEqual(episode.episode_id, "5000")
            self.assertEqual(
                episode.instruction,
                "Move the black tape to the left of the measuring tape farthest from you",
            )
            self.assertEqual(episode.exterior1_path, root / "videos" / "train" / "5000" / "0.mp4")
            self.assertEqual(episode.exterior2_path, root / "videos" / "train" / "5000" / "1.mp4")
            self.assertEqual(episode.wrist_path, root / "videos" / "train" / "5000" / "2.mp4")

    def test_lists_all_episodes_from_annotation_tree_in_numeric_order(self):
        from propose.droid_tacc_dataset import list_droid_tacc_episodes

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "annotation" / "train").mkdir(parents=True)
            (root / "annotation" / "val").mkdir(parents=True)

            for episode_id, split in (("12", "val"), ("2", "train")):
                video_dir = root / "videos" / split / episode_id
                video_dir.mkdir(parents=True)
                for name in ("0.mp4", "1.mp4", "2.mp4"):
                    (video_dir / name).write_bytes(b"")
                payload = {
                    "episode_id": int(episode_id),
                    "texts": [f"instruction {episode_id}"],
                    "videos": [
                        {"video_path": f"videos/{split}/{episode_id}/0.mp4"},
                        {"video_path": f"videos/{split}/{episode_id}/1.mp4"},
                        {"video_path": f"videos/{split}/{episode_id}/2.mp4"},
                    ],
                }
                (root / "annotation" / split / f"{episode_id}.json").write_text(json.dumps(payload), encoding="utf-8")

            episodes = list_droid_tacc_episodes(root)

            self.assertEqual([episode.episode_id for episode in episodes], ["2", "12"])
            self.assertEqual([episode.split for episode in episodes], ["train", "val"])

    def test_excludes_episode_ids_loaded_from_range_file(self):
        from propose.droid_tacc_dataset import (
            filter_episodes_by_exclusion_files,
            list_droid_tacc_episodes,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "annotation" / "train").mkdir(parents=True)

            for episode_id in ("4999", "5000", "5001", "5999", "6000"):
                video_dir = root / "videos" / "train" / episode_id
                video_dir.mkdir(parents=True)
                for name in ("0.mp4", "1.mp4", "2.mp4"):
                    (video_dir / name).write_bytes(b"")
                payload = {
                    "episode_id": int(episode_id),
                    "texts": [f"instruction {episode_id}"],
                    "videos": [
                        {"video_path": f"videos/train/{episode_id}/0.mp4"},
                        {"video_path": f"videos/train/{episode_id}/1.mp4"},
                        {"video_path": f"videos/train/{episode_id}/2.mp4"},
                    ],
                }
                (root / "annotation" / "train" / f"{episode_id}.json").write_text(
                    json.dumps(payload),
                    encoding="utf-8",
                )

            exclude_file = root / "exclude.txt"
            exclude_file.write_text("5000-5999\n# keep this comment ignored\n", encoding="utf-8")

            episodes = list_droid_tacc_episodes(root)
            filtered = filter_episodes_by_exclusion_files(episodes, [exclude_file])

            self.assertEqual(
                [episode.episode_id for episode in filtered],
                ["4999", "6000"],
            )


if __name__ == "__main__":
    unittest.main()
