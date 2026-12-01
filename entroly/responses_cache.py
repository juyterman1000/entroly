"""Opt-in request shaping for the cache report in openai/codex#62312."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit

_AFFECTED_MODEL = re.compile(r"gpt-6\.2-(?:sol|astra)(?:-\d{4}-\d{2}-\d{2})?")


def relocate_instructions(body: dict[str, Any], base_url: str) -> tuple[dict[str, Any], str]:
    """Preserve instruction text while moving it into a leading developer item."""
    if urlsplit(base_url).hostname != "api.openai.com":
        return body, "skipped-upstream"
    if not _AFFECTED_MODEL.fullmatch(str(body.get("model", ""))):
        return body, "skipped-model"
    if any(body.get(key) is not None for key in ("previous_response_id", "conversation", "prompt")):
        return body, "skipped-stateful"
    instructions = body.get("instructions")
    if not isinstance(instructions, str) or not instructions:
        return body, "skipped-instructions"
    items = body.get("input")
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        return body, "skipped-input"
    if any(item.get("role") == "system" for item in items):
        return body, "skipped-system-message"
    position = 1 if items and items[0].get("type") == "additional_tools" else 0
    updated = dict(body)
    updated.pop("instructions")
    updated["input"] = [
        *items[:position],
        {"type": "message", "role": "developer", "content": instructions},
        *items[position:],
    ]
    return updated, "applied"
