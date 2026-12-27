"""Compatibility shim — implementation moved to ``ieee_ai_chatbot.storage.chat_history``."""

from .storage.chat_history import ChatHistoryManager, ChatHistoryRepository

__all__ = ["ChatHistoryManager", "ChatHistoryRepository"]
