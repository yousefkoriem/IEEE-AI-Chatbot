"""Compatibility shim — implementations moved to ``ieee_ai_chatbot.agents``."""

from .agents.base import BaseChatAgent
from .agents.factory import AgentFactory
from .agents.rag_agent import SUGGESTION_SYSTEM_PROMPT, RAGAgent
from .agents.tool_agent import ToolCallingRAGAgent
from .core.text import extract_text as _extract_text
from .core.text import message_text as _message_text

__all__ = [
    "AgentFactory",
    "BaseChatAgent",
    "RAGAgent",
    "SUGGESTION_SYSTEM_PROMPT",
    "ToolCallingRAGAgent",
    "_extract_text",
    "_message_text",
]
