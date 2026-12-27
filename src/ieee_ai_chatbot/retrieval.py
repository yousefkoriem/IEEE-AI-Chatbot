"""Compatibility shim — implementation moved to ``ieee_ai_chatbot.rag.web_search``."""

from .rag.web_search import (
    DuckDuckGoSearchProvider,
    GoogleSearchProvider,
    SearchProviderRegistry,
    SerpApiSearchProvider,
    TavilySearchProvider,
    search_web_snippets,
)

__all__ = [
    "DuckDuckGoSearchProvider",
    "GoogleSearchProvider",
    "SearchProviderRegistry",
    "SerpApiSearchProvider",
    "TavilySearchProvider",
    "search_web_snippets",
]
