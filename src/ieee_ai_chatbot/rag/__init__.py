"""RAG layer: extractors, web search, retrievers, ingestion, watcher, and stats."""

from .extractors import (
    SUPPORTED_EXTENSIONS,
    DocExtractor,
    DocxExtractor,
    ExtractorRegistry,
    HtmlExtractor,
    MarkdownExtractor,
    PdfExtractor,
    PptxExtractor,
    extract_page_text,
    extract_text_from_file,
)
from .ingestion import IngestionService
from .retrievers import (
    FallbackRetrievalChain,
    LocalFileRetriever,
    LocalRetriever,
    PineconeRetriever,
    TTLCache,
    WebSearchRetriever,
    expand_query,
    is_trivial_greeting,
)
from .stats import (
    KnowledgeBaseStatsService,
    delete_source,
    get_kb_stats,
    get_source_chunks,
    list_all_sources,
    search_chunks,
)
from .watcher import DocChangeHandler, DocWatcher
from .web_search import (
    DuckDuckGoSearchProvider,
    GoogleSearchProvider,
    SearchProviderRegistry,
    SerpApiSearchProvider,
    TavilySearchProvider,
    search_web_snippets,
)

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "DocChangeHandler",
    "DocExtractor",
    "DocWatcher",
    "DocxExtractor",
    "DuckDuckGoSearchProvider",
    "ExtractorRegistry",
    "FallbackRetrievalChain",
    "GoogleSearchProvider",
    "HtmlExtractor",
    "IngestionService",
    "KnowledgeBaseStatsService",
    "LocalFileRetriever",
    "LocalRetriever",
    "MarkdownExtractor",
    "PdfExtractor",
    "PineconeRetriever",
    "PptxExtractor",
    "SearchProviderRegistry",
    "SerpApiSearchProvider",
    "TTLCache",
    "TavilySearchProvider",
    "WebSearchRetriever",
    "delete_source",
    "expand_query",
    "extract_page_text",
    "extract_text_from_file",
    "get_kb_stats",
    "get_source_chunks",
    "is_trivial_greeting",
    "list_all_sources",
    "search_chunks",
    "search_web_snippets",
]
