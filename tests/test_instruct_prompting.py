import unittest
from pathlib import Path
import tempfile

from PIL import Image


class InstructPromptingTests(unittest.TestCase):
    def _make_temp_image(self) -> Path:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        image_path = Path(temp_dir.name) / "mock.png"
        Image.new("RGB", (8, 8), color=(255, 255, 255)).save(image_path)
        return image_path

    def test_compare_messages_include_no_reasoning_system_instruction(self):
        from compare.compare_exterior_views_qwen3vl import build_compare_messages

        messages = build_compare_messages(Path("/tmp/mock_compare.jpg"))
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Do not output chain-of-thought", messages[0]["content"][0]["text"])
        self.assertEqual(messages[1]["role"], "user")

    def test_compare_answer_only_messages_request_single_json_object(self):
        from compare.compare_exterior_views_qwen3vl import build_compare_messages

        messages = build_compare_messages(Path("/tmp/mock_compare.jpg"), answer_only=True)
        self.assertIn("single JSON object", messages[1]["content"][1]["text"])
        self.assertIn('"better_side"', messages[1]["content"][1]["text"])

    def test_compare_messages_work_with_qwen_processor(self):
        from transformers import AutoProcessor
        from compare.compare_exterior_views_qwen3vl import build_compare_messages

        image_path = self._make_temp_image()
        processor = AutoProcessor.from_pretrained(
            "/scratch/project/prj-02-phai-lab/lulin/fewshotWM/qwen_cache",
            local_files_only=True,
            trust_remote_code=False,
        )
        messages = build_compare_messages(image_path)
        inputs = processor.apply_chat_template(
            messages,
            chat_template=getattr(processor, "chat_template", None),
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        self.assertIn("input_ids", inputs)

    def test_proposal_messages_include_no_reasoning_system_instruction(self):
        from propose.vlm_sam3_target_object_on_compare_view import build_target_proposal_messages

        messages = build_target_proposal_messages(
            prompt_image_path=Path("/tmp/mock_proposal.jpg"),
            prompt_text="Task instruction:\nmove the cup",
            answer_only=False,
        )
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Do not output chain-of-thought", messages[0]["content"][0]["text"])

    def test_proposal_answer_only_messages_request_single_json_object(self):
        from propose.vlm_sam3_target_object_on_compare_view import build_target_proposal_messages

        messages = build_target_proposal_messages(
            prompt_image_path=Path("/tmp/mock_proposal.jpg"),
            prompt_text="Task instruction:\nmove the cup",
            answer_only=True,
        )
        self.assertIn("single JSON object", messages[1]["content"][1]["text"])
        self.assertIn('"manipulated_target"', messages[1]["content"][1]["text"])

    def test_proposal_messages_work_with_qwen_processor(self):
        from transformers import AutoProcessor
        from propose.vlm_sam3_target_object_on_compare_view import build_target_proposal_messages

        image_path = self._make_temp_image()
        processor = AutoProcessor.from_pretrained(
            "/scratch/project/prj-02-phai-lab/lulin/fewshotWM/qwen_cache",
            local_files_only=True,
            trust_remote_code=False,
        )
        messages = build_target_proposal_messages(
            prompt_image_path=image_path,
            prompt_text="Task instruction:\nmove the cup",
            answer_only=False,
        )
        inputs = processor.apply_chat_template(
            messages,
            chat_template=getattr(processor, "chat_template", None),
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        self.assertIn("input_ids", inputs)


if __name__ == "__main__":
    unittest.main()
