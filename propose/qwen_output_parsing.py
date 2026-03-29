from __future__ import annotations

import json
import re


def build_nonthinking_chat_template(chat_template: str) -> str:
    target = "{{- '<|im_start|>assistant\\n<think>\\n' }}"
    replacement = "{{- '<|im_start|>assistant\\n' }}"
    if target in chat_template:
        return chat_template.replace(target, replacement)
    return chat_template.replace("<|im_start|>assistant\\n<think>\\n", "<|im_start|>assistant\\n")


def extract_answer_text(raw_text: str) -> str:
    text = raw_text.strip()
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text


def has_unclosed_thinking_block(raw_text: str) -> bool:
    text = raw_text.strip()
    return "<think>" in text and "</think>" not in text


def _strip_value(text: str) -> str:
    value = re.sub(r"\s+", " ", text.strip().strip(" .,:;\"'"))
    value = re.split(r"\b(?:because|since|as it is|as the|for sam3|for segmentation)\b", value, maxsplit=1, flags=re.IGNORECASE)[0]
    value = re.sub(r"^(?:the|a|an)\s+", "", value, flags=re.IGNORECASE)
    return value.strip(" .,:;\"'")


def _extract_via_pattern(text: str, patterns: list[str]) -> str:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return _strip_value(match.group(1))
    return ""


def extract_json_like_payload(raw_text: str) -> dict:
    candidates = [extract_answer_text(raw_text)]
    full_text = raw_text.strip()
    if full_text not in candidates:
        candidates.append(full_text)

    for text in candidates:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
        if fenced:
            try:
                return json.loads(fenced.group(1))
            except json.JSONDecodeError:
                pass

        inline = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        if inline:
            try:
                return json.loads(inline.group(1))
            except json.JSONDecodeError:
                pass

        partial = {}
        for key in ["manipulated_target", "sam_target", "target_type", "reason", "target_object"]:
            match = re.search(rf'"{key}"\s*:\s*"([^"\n\r]*)', text)
            if match:
                partial[key] = match.group(1).strip()

        if "manipulated_target" not in partial:
            partial["manipulated_target"] = _extract_via_pattern(
                text,
                [
                    r"manipulated target is ([^.\n]+)",
                    r"target object is ([^.\n]+)",
                    r"true manipulated target is ([^.\n]+)",
                ],
            )
        if "sam_target" not in partial:
            partial["sam_target"] = _extract_via_pattern(
                text,
                [
                    r"for sam3(?: video segmentation)?(?:,|:)? use ([^.\n]+)",
                    r"sam[_ ]?target(?: is|:)? ([^.\n]+)",
                    r"best short text prompt(?: is|:)? ([^.\n]+)",
                ],
            )
        if "target_type" not in partial:
            partial["target_type"] = _extract_via_pattern(
                text,
                [
                    r"target[_ ]?type(?: is|:)? ([^.\n]+)",
                    r"type(?: is|:)? (object|part|deformable|container|surface)",
                ],
            ).lower()
        if "reason" not in partial:
            partial["reason"] = _extract_via_pattern(
                text,
                [
                    r"reason(?: is|:)? ([^.\n]+)",
                    r"because ([^.\n]+)",
                ],
            )

        partial = {k: v for k, v in partial.items() if v}
        if partial:
            if "sam_target" not in partial and "manipulated_target" in partial:
                partial["sam_target"] = partial["manipulated_target"]
            return partial

    raise ValueError(f"Could not parse JSON from: {raw_text}")


def _extract_float(text: str, pattern: str) -> float | None:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _extract_compare_side(text: str) -> str:
    normalized = text.strip().lower()
    if normalized in {"left", "right", "tie"}:
        return normalized

    patterns = [
        r'"better_side"\s*:\s*"(left|right|tie)',
        r"\bbetter[_ ]?side(?: is|:)?\s*(left|right|tie)\b",
        r"\bso\s*,?\s*(left|right)\s+(?:view\s+)?is\s+better\b",
        r"\b(left|right)\s+is\s+better\b",
        r"\b(left|right)\s+view\s+is\s+better\b",
        r"\b(?:choose|prefer|pick)\s+(left|right|tie)\b",
        r"\bthis is a\s+(tie)\b",
        r"\bresult is a\s+(tie)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).lower()
    return ""


def extract_compare_choice_payload(raw_text: str) -> dict:
    candidates = [extract_answer_text(raw_text)]
    full_text = raw_text.strip()
    if full_text not in candidates:
        candidates.append(full_text)

    for text in candidates:
        try:
            payload = json.loads(text)
            side = str(payload.get("better_side", "")).strip().lower()
            if side in {"left", "right", "tie"}:
                return payload
        except json.JSONDecodeError:
            pass

        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
        if fenced:
            try:
                payload = json.loads(fenced.group(1))
                side = str(payload.get("better_side", "")).strip().lower()
                if side in {"left", "right", "tie"}:
                    return payload
            except json.JSONDecodeError:
                pass

        inline = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        if inline:
            try:
                payload = json.loads(inline.group(1))
                side = str(payload.get("better_side", "")).strip().lower()
                if side in {"left", "right", "tie"}:
                    return payload
            except json.JSONDecodeError:
                pass

        better_side = _extract_compare_side(text)
        if not better_side:
            continue

        confidence = _extract_float(text, r'"confidence"\s*:\s*([0-9]*\.?[0-9]+)')
        if confidence is None:
            confidence = _extract_float(text, r"\bconfidence(?: is|:)?\s*([0-9]*\.?[0-9]+)\b")

        reason = ""
        reason_match = re.search(r'"reason"\s*:\s*"([^"\n\r]*)', text, flags=re.IGNORECASE)
        if reason_match:
            reason = reason_match.group(1).strip()
        if not reason:
            reason = text.strip()

        return {
            "better_side": better_side,
            "confidence": confidence,
            "reason": reason,
        }

    raise ValueError(f"Could not parse compare choice from: {raw_text}")


def should_retry_compare_choice(raw_text: str) -> bool:
    text = raw_text.strip()
    if not text:
        return True

    if has_unclosed_thinking_block(text):
        return True

    if "<think>" not in text and "</think>" not in text:
        return False

    try:
        extract_compare_choice_payload(text)
        return False
    except ValueError:
        return True
