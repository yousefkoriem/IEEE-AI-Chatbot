"""Conversation history formatting and legacy artifact cleanup helpers."""

from __future__ import annotations

import re
from typing import Any


def strip_ui_artifacts(text: str) -> str:
    """Remove legacy references, confidence badges, and follow-up chips."""
    refs_idx = text.find("\U0001f4da")
    if refs_idx != -1:
        text = text[:refs_idx]
    text = re.sub(r"\n[\U0001f7e2\U0001f7e1\U0001f534\U0001f310] Confidence: \w+", "", text)
    followup_idx = text.find("\nFollow-up:\n")
    if followup_idx != -1:
        text = text[:followup_idx]
    sources_idx = text.find("\nSources:\n")
    if sources_idx != -1:
        text = text[:sources_idx]
    return text.strip()


def history_to_text(history: list[dict[str, str]] | list[list[str]] | None) -> str:
    if not history:
        return ""
    lines: list[str] = []
    if isinstance(history[0], dict):
        for msg in history:
            lines.append(f"{msg.get('role', 'user')}: {msg.get('content', '')}")
        return "\n".join(lines)

    for pair in history:
        if len(pair) != 2:
            continue
        lines.append(f"user: {pair[0]}")
        lines.append(f"assistant: {pair[1]}")
    return "\n".join(lines)


def normalize_history(history: Any) -> list[dict[str, str]]:
    if not isinstance(history, list):
        return []
    normalized: list[dict[str, str]] = []
    for item in history:
        if isinstance(item, dict):
            role = str(item.get("role", "")).strip()
            content = str(item.get("content", "")).strip()
            if role in {"user", "assistant"} and content:
                normalized.append({"role": role, "content": content})
            continue
        if isinstance(item, list | tuple) and len(item) == 2:
            user_text = str(item[0]).strip()
            assistant_text = str(item[1]).strip()
            if user_text:
                normalized.append({"role": "user", "content": user_text})
            if assistant_text:
                normalized.append({"role": "assistant", "content": assistant_text})
    return normalized
