import tempfile
import unittest
from pathlib import Path

import numpy as np


class MaskSavingTests(unittest.TestCase):
    def test_saves_full_frame_object_and_arm_masks_as_binary_pngs(self):
        from propose.vlm_sam3_target_object_on_compare_view import save_selected_masks

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            mask_root = root / "masks" / "5000" / "exterior_1_left"
            arm_masks = {
                0: np.array([[True, False], [False, False]], dtype=bool),
                1: np.array([[False, True], [False, False]], dtype=bool),
            }
            object_masks = {
                0: np.array([[False, False], [True, False]], dtype=bool),
                1: np.array([[False, False], [False, True]], dtype=bool),
            }

            save_selected_masks(mask_root, arm_masks, object_masks, total_frames=2, frame_shape=(2, 2))

            expected_paths = [
                mask_root / "arm" / "frame_0000.png",
                mask_root / "arm" / "frame_0001.png",
                mask_root / "object" / "frame_0000.png",
                mask_root / "object" / "frame_0001.png",
            ]
            for path in expected_paths:
                self.assertTrue(path.exists(), path)

            arm_pixels = np.asarray(__import__("PIL.Image").Image.open(mask_root / "arm" / "frame_0000.png"))
            object_pixels = np.asarray(__import__("PIL.Image").Image.open(mask_root / "object" / "frame_0001.png"))
            self.assertEqual(sorted(np.unique(arm_pixels).tolist()), [0, 255])
            self.assertEqual(sorted(np.unique(object_pixels).tolist()), [0, 255])


if __name__ == "__main__":
    unittest.main()
