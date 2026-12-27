"""Compatibility shim — implementation moved to ``ieee_ai_chatbot.rag.ingestion``.

Resolves ``get_vector_store`` from this module namespace so existing test
monkeypatches targeting ``ieee_ai_chatbot.ingest.get_vector_store`` continue
to work unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .core.config import Settings
from .rag.extractors import (
    SUPPORTED_EXTENSIONS,
    ExtractorRegistry,
    PdfExtractor,
    extract_page_text as _extract_page_text,
    extract_text_from_file as _extract_text,
)
from .rag.ingestion import IngestionService, _crawl_same_domain
from .storage.manifest import (
    load_manifest as _load_manifest,
    save_manifest as _save_manifest,
    sha256_file as _sha256_file,
)
from .storage.vectorstores import get_vector_store


def _extract_pdf_text(path: Path) -> str:
    return PdfExtractor().extract(path)


def _service(settings: Settings) -> IngestionService:
    return IngestionService(
        settings,
        vector_store_factory=lambda cfg: get_vector_store(cfg),
        extractor_registry=ExtractorRegistry.default(),
    )


def ingest_files(settings: Settings, file_paths: list[str], origin: str = "local") -> dict[str, int]:
    return _service(settings).ingest_files(file_paths, origin=origin)


def sync_local_docs(settings: Settings) -> dict[str, int]:
    return _service(settings).sync_local_docs()


def ingest_website(settings: Settings, start_url: str, max_pages: int = 25) -> dict[str, int]:
    return _service(settings).ingest_website(start_url, max_pages=max_pages)


def ingest_url_list(
    settings: Settings,
    urls: list[str],
    progress_fn: Callable[..., Any] | None = None,
) -> dict[str, int]:
    return _service(settings).ingest_url_list(urls, progress_fn=progress_fn)


def ingest_text(settings: Settings, text: str, source_name: str, origin: str = "text") -> dict[str, int]:
    return _service(settings).ingest_text(text, source_name=source_name, origin=origin)


__all__ = [
    "SUPPORTED_EXTENSIONS",
    "IngestionService",
    "_crawl_same_domain",
    "_extract_page_text",
    "_extract_pdf_text",
    "_extract_text",
    "_load_manifest",
    "_save_manifest",
    "_sha256_file",
    "get_vector_store",
    "ingest_files",
    "ingest_text",
    "ingest_url_list",
    "ingest_website",
    "sync_local_docs",
]
