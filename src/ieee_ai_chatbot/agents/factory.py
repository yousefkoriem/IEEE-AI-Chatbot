"""Factory selecting the configured chat agent implementation."""

from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..core.exceptions import ConfigurationError
from ..core.interfaces import BaseChatAgent
from .rag_agent import RAGAgent
from .tool_agent import ToolCallingRAGAgent


class AgentFactory:
    """Constructs a ``BaseChatAgent`` according to ``settings.agent_mode``."""

    _MODES = {
        "rag": RAGAgent,
        "tool": ToolCallingRAGAgent,
    }

    @classmethod
    def supported_modes(cls) -> tuple[str, ...]:
        return tuple(cls._MODES.keys())

    @classmethod
    def create(
        cls,
        settings: Settings,
        *,
        mode: str | None = None,
        get_chunk_boosts=None,
        vectorstore: Any = None,
    ) -> BaseChatAgent:
        selected = (mode or getattr(settings, "agent_mode", "rag") or "rag").strip().lower()
        agent_cls = cls._MODES.get(selected)
        if agent_cls is None:
            raise ConfigurationError(
                f"Unknown AGENT_MODE '{selected}'. Expected one of: {', '.join(cls._MODES)}."
            )
        return agent_cls(
            settings,
            get_chunk_boosts=get_chunk_boosts,
            vectorstore=vectorstore,
        )
