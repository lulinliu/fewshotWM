import unittest


class QwenOutputParsingTests(unittest.TestCase):
    def test_builds_nonthinking_template_from_qwen_chat_template(self):
        from propose.qwen_output_parsing import build_nonthinking_chat_template

        template = "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>\\n' }}{%- endif %}"
        out = build_nonthinking_chat_template(template)
        self.assertIn("<|im_start|>assistant\\n", out)
        self.assertNotIn("<think>", out)

    def test_extracts_structured_fields_from_freeform_thinking_output(self):
        from propose.qwen_output_parsing import extract_json_like_payload

        raw = (
            "So, let's tackle this step by step. "
            "The manipulated target is the black tape because the instruction says to move it. "
            "For SAM3, use black tape. "
            "target_type: object. "
            "reason: moved by gripper."
        )
        parsed = extract_json_like_payload(raw)
        self.assertEqual(parsed["manipulated_target"], "black tape")
        self.assertEqual(parsed["sam_target"], "black tape")
        self.assertEqual(parsed["target_type"], "object")
        self.assertEqual(parsed["reason"], "moved by gripper")

    def test_detects_unclosed_thinking_block(self):
        from propose.qwen_output_parsing import has_unclosed_thinking_block

        raw = (
            "<think>\n"
            "So, let's tackle this problem step by step. "
            "The task is to move the black tape.\n"
        )
        self.assertTrue(has_unclosed_thinking_block(raw))

    def test_extracts_answer_text_after_completed_thinking_block(self):
        from propose.qwen_output_parsing import extract_answer_text, extract_json_like_payload

        raw = (
            "<think>\n"
            "The robot is moving the black tape.\n"
            "</think>\n\n"
            '{"manipulated_target":"black tape","sam_target":"black tape","target_type":"object","reason":"named in instruction"}'
        )
        self.assertEqual(
            extract_answer_text(raw),
            '{"manipulated_target":"black tape","sam_target":"black tape","target_type":"object","reason":"named in instruction"}',
        )
        parsed = extract_json_like_payload(raw)
        self.assertEqual(parsed["manipulated_target"], "black tape")

    def test_extracts_compare_choice_from_thinking_verdict_with_comma(self):
        from propose.qwen_output_parsing import extract_compare_choice_payload

        raw = (
            "<think>\n"
            "LEFT has clearer target visibility.\n"
            "So, LEFT is better because target is clearer, less occluded, and interaction is visible.\n"
            "</think>\n\n"
            '{"better_side'
        )

        parsed = extract_compare_choice_payload(raw)
        self.assertEqual(parsed["better_side"], "left")

    def test_extracts_compare_choice_from_plain_right_is_better_verdict(self):
        from propose.qwen_output_parsing import extract_compare_choice_payload

        raw = "RIGHT is better because the target is sharper and less occluded."

        parsed = extract_compare_choice_payload(raw)
        self.assertEqual(parsed["better_side"], "right")

    def test_detects_compare_output_needing_retry_when_only_thinking_is_present(self):
        from propose.qwen_output_parsing import should_retry_compare_choice

        raw = (
            "<think>\n"
            "So, let's analyze the problem. We need to choose between LEFT and RIGHT views.\n"
            "LEFT VIEW might be more occluded. RIGHT VIEW might be clearer.\n"
            "Let's check more frames.\n"
        )

        self.assertTrue(should_retry_compare_choice(raw))

    def test_does_not_retry_compare_output_once_verdict_is_present(self):
        from propose.qwen_output_parsing import should_retry_compare_choice

        raw = (
            "<think>\n"
            "RIGHT VIEW is clearer.\n"
            "</think>\n\n"
            '{"better_side":"right","confidence":0.9,"reason":"right view shows target more clearly"}'
        )

        self.assertFalse(should_retry_compare_choice(raw))


if __name__ == "__main__":
    unittest.main()
