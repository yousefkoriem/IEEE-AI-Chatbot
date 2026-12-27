"""Compatibility shim — implementation moved to ``ieee_ai_chatbot.rag.retrievers``."""

from .rag.retrievers import LocalFileRetriever, LocalRetriever

__all__ = ["LocalFileRetriever", "LocalRetriever"]
