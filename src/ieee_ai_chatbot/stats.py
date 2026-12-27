"""Compatibility shim — implementation moved to ``ieee_ai_chatbot.rag.stats``."""

from .rag.stats import (
    KnowledgeBaseStatsService,
    delete_source,
    get_kb_stats,
    get_source_chunks,
    list_all_sources,
    search_chunks,
)

__all__ = [
    "KnowledgeBaseStatsService",
    "delete_source",
    "get_kb_stats",
    "get_source_chunks",
    "list_all_sources",
    "search_chunks",
]
