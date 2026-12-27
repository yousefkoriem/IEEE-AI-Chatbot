"""Compatibility shim — implementation moved to ``ieee_ai_chatbot.storage.sharing``."""

from .storage.sharing import ShareManager, ShareRepository

__all__ = ["ShareManager", "ShareRepository"]
