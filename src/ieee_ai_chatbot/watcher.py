"""Compatibility shim — implementation moved to ``ieee_ai_chatbot.rag.watcher``."""

from .rag.watcher import DocChangeHandler, DocWatcher

__all__ = ["DocChangeHandler", "DocWatcher"]
