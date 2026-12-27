"""Compatibility shim — implementation moved to ``ieee_ai_chatbot.interfaces.api``."""

from .interfaces.api import (
    ChatRequest,
    ChatResponse,
    HistoryResponse,
    SessionChatRequest,
    build_api,
    build_router,
)

__all__ = [
    "ChatRequest",
    "ChatResponse",
    "HistoryResponse",
    "SessionChatRequest",
    "build_api",
    "build_router",
]
