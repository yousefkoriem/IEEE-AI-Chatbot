"""Helpers for flattening LangChain v1 message content blocks to plain text."""

from __future__ import annotations

from typing import Any


def extract_text(content: Any) -> str:
    """Flatten LangChain message content into plain text.

    ``langchain-core >= 1.0`` returns ``AIMessage.content`` as a list of content
    blocks (``{"type": "text", "text": ...}``) instead of a plain string, so
    stringifying the content renders raw block dictionaries into the answer.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") in (None, "text"):
                    text = block.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            else:
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    text = getattr(content, "text", None)
    if isinstance(text, str):
        return text
    return str(content)


def message_text(message: Any) -> str:
    """Return the plain text of a LangChain message or streamed chunk.

    Prefers the library's ``text`` accessor (``langchain-core >= 1.0``) and falls
    back to manual block extraction so plain-string responses keep working.
    """
    try:
        text = getattr(message, "text", None)
    except Exception:  # pragma: no cover - defensive against version differences
        text = None
    if isinstance(text, str) and text:
        return text
    return extract_text(getattr(message, "content", message))
