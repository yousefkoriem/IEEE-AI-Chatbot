"""Document, raw text, and website ingestion service."""

from __future__ import annotations

import hashlib
import logging
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable

from ..core.config import Settings
from ..storage.manifest import ManifestStore, sha256_file
from ..storage.vectorstores import get_vector_store
from .extractors import ExtractorRegistry, extract_page_text

logger = logging.getLogger(__name__)

_DEFAULT_SEPARATORS = ["\n## ", "\n### ", "\n\n", "\n|", "\n- ", "\n", " ", ""]


def _build_file_documents(path: Path, source_id: str, text: str) -> list[Document]:
    return [
        Document(
            page_content=text,
            metadata={
                "source": source_id,
                "filename": path.name,
                "suffix": path.suffix.lower(),
            },
        )
    ]


def _website_chunks_to_documents(url: str, text: str, title: str) -> list[Document]:
    return [
        Document(
            page_content=text,
            metadata={
                "source": url,
                "url": url,
                "title": title,
                "suffix": ".html",
                "filename": url,
            },
        )
    ]


def _crawl_same_domain(
    start_url: str,
    max_pages: int,
    timeout_seconds: int,
) -> list[dict[str, str]]:
    parsed_start = urlparse(start_url)
    base_domain = parsed_start.netloc
    if not parsed_start.scheme:
        start_url = f"https://{start_url}"

    queue: deque[str] = deque([start_url])
    visited: set[str] = set()
    pages: list[dict[str, str]] = []
    headers = {"User-Agent": "IEEE-AI-Chatbot-RAG/1.0 (+https://ieee-mangment.vercel.app/)"}

    while queue and len(pages) < max_pages:
        url = queue.popleft()
        if url in visited:
            continue
        visited.add(url)

        try:
            response = requests.get(url, timeout=timeout_seconds, headers=headers)
            if response.status_code >= 400:
                continue
            if "text/html" not in response.headers.get("Content-Type", ""):
                continue
        except requests.RequestException:
            continue

        text, title = extract_page_text(response.text)
        if text:
            pages.append({"url": url, "text": text, "title": title})

        soup = BeautifulSoup(response.text, "html.parser")
        for a_tag in soup.find_all("a", href=True):
            absolute = urljoin(url, a_tag["href"]).split("#", 1)[0]
            parsed = urlparse(absolute)
            if parsed.scheme not in {"http", "https"} or parsed.netloc != base_domain:
                continue
            if absolute not in visited:
                queue.append(absolute)

    return pages


class IngestionService:
    """Orchestrates extraction, chunking, manifest tracking, and vector upserts."""

    def __init__(
        self,
        settings: Settings,
        *,
        vector_store: Any = None,
        vector_store_factory: Callable[[Settings], Any] | None = None,
        extractor_registry: ExtractorRegistry | None = None,
        manifest_store: ManifestStore | None = None,
    ) -> None:
        self.settings = settings
        self._vector_store = vector_store
        self._vector_store_factory = vector_store_factory or get_vector_store
        self._extractors = extractor_registry or ExtractorRegistry.default()
        self._manifest = manifest_store or ManifestStore(settings.manifest_path)

    def _get_store(self) -> Any:
        if self._vector_store is not None:
            return self._vector_store
        return self._vector_store_factory(self.settings)

    def _make_splitter(self) -> RecursiveCharacterTextSplitter:
        return RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            separators=_DEFAULT_SEPARATORS,
        )

    @traceable(run_type="chain", name="ingest_files")
    def ingest_files(self, file_paths: list[str], origin: str = "local") -> dict[str, int]:
        vector_store = self._get_store()
        splitter = self._make_splitter()
        manifest = self._manifest.load()
        sources = manifest.setdefault("sources", {})
        supported = self._extractors.supported_extensions

        indexed = 0
        skipped = 0
        deleted = 0

        for raw_path in file_paths:
            path = Path(raw_path)
            if not path.exists() or path.suffix.lower() not in supported:
                skipped += 1
                continue

            source_id = str(path.resolve())
            file_hash = sha256_file(path)
            existing = sources.get(source_id)
            if existing and existing.get("hash") == file_hash:
                skipped += 1
                continue

            text = self._extractors.extract(path)
            if not text:
                skipped += 1
                continue

            chunks = splitter.split_documents(_build_file_documents(path, source_id, text))
            chunk_ids: list[str] = []
            for idx, chunk in enumerate(chunks):
                chunk_id = hashlib.sha1(f"{source_id}:{file_hash}:{idx}".encode("utf-8")).hexdigest()
                chunk.metadata["chunk_id"] = chunk_id
                chunk.metadata["origin"] = origin
                chunk.metadata["hash"] = file_hash
                chunk_ids.append(chunk_id)

            if existing and existing.get("chunk_ids"):
                vector_store.delete(ids=existing["chunk_ids"])
                deleted += len(existing["chunk_ids"])

            vector_store.add_documents(documents=chunks, ids=chunk_ids)
            sources[source_id] = {
                "hash": file_hash,
                "chunk_ids": chunk_ids,
                "origin": origin,
            }
            indexed += 1

        self._manifest.save(manifest)
        return {"indexed": indexed, "skipped": skipped, "deleted": deleted}

    def sync_local_docs(self) -> dict[str, int]:
        search_roots = [
            Path(self.settings.docs_pdf_dir),
            Path(self.settings.docs_ppt_dir),
            Path(self.settings.docs_doc_dir),
        ]
        supported = self._extractors.supported_extensions
        all_files: list[str] = []
        for root in search_roots:
            if not root.exists():
                continue
            for file_path in root.rglob("*"):
                if file_path.is_file() and file_path.suffix.lower() in supported:
                    all_files.append(str(file_path))

        result = self.ingest_files(all_files, origin="local")

        manifest = self._manifest.load()
        sources = manifest.setdefault("sources", {})
        active_sources = {str(Path(path).resolve()) for path in all_files}
        vector_store = self._get_store()

        delete_count = 0
        removed_sources: list[str] = []
        for source_id, meta in list(sources.items()):
            if meta.get("origin") != "local" or source_id in active_sources:
                continue
            chunk_ids = meta.get("chunk_ids", [])
            if chunk_ids:
                vector_store.delete(ids=chunk_ids)
                delete_count += len(chunk_ids)
            removed_sources.append(source_id)

        for source_id in removed_sources:
            sources.pop(source_id, None)

        self._manifest.save(manifest)
        result["deleted"] += delete_count
        result["total_files"] = len(all_files)
        return result

    @traceable(run_type="chain", name="ingest_website")
    def ingest_website(self, start_url: str, max_pages: int = 25) -> dict[str, int]:
        pages = _crawl_same_domain(
            start_url=start_url,
            max_pages=max_pages,
            timeout_seconds=self.settings.website_timeout_seconds,
        )
        vector_store = self._get_store()
        splitter = self._make_splitter()
        manifest = self._manifest.load()
        sources = manifest.setdefault("sources", {})

        indexed = 0
        skipped = 0
        deleted = 0

        for page in pages:
            url = page["url"]
            text = page["text"]
            title = page["title"]
            content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

            existing = sources.get(url)
            if existing and existing.get("hash") == content_hash:
                skipped += 1
                continue

            chunks = splitter.split_documents(_website_chunks_to_documents(url, text, title))
            chunk_ids: list[str] = []
            for idx, chunk in enumerate(chunks):
                chunk_id = hashlib.sha1(f"{url}:{content_hash}:{idx}".encode("utf-8")).hexdigest()
                chunk.metadata["chunk_id"] = chunk_id
                chunk.metadata["origin"] = "website"
                chunk.metadata["hash"] = content_hash
                chunk_ids.append(chunk_id)

            if existing and existing.get("chunk_ids"):
                vector_store.delete(ids=existing["chunk_ids"])
                deleted += len(existing["chunk_ids"])

            vector_store.add_documents(documents=chunks, ids=chunk_ids)
            sources[url] = {
                "hash": content_hash,
                "chunk_ids": chunk_ids,
                "origin": "website",
            }
            indexed += 1

        parsed_start = urlparse(start_url if "://" in start_url else f"https://{start_url}")
        crawled_urls = {page["url"] for page in pages}
        stale_sources: list[str] = []
        for source_id, meta in list(sources.items()):
            if meta.get("origin") != "website":
                continue
            if urlparse(source_id).netloc != parsed_start.netloc or source_id in crawled_urls:
                continue
            chunk_ids = meta.get("chunk_ids", [])
            if chunk_ids:
                vector_store.delete(ids=chunk_ids)
                deleted += len(chunk_ids)
            stale_sources.append(source_id)

        for source_id in stale_sources:
            sources.pop(source_id, None)

        self._manifest.save(manifest)
        return {
            "indexed": indexed,
            "skipped": skipped,
            "deleted": deleted,
            "total_pages": len(pages),
        }

    @traceable(run_type="chain", name="ingest_url_list")
    def ingest_url_list(
        self,
        urls: list[str],
        progress_fn: Callable[..., Any] | None = None,
    ) -> dict[str, int]:
        total = {"indexed": 0, "skipped": 0, "deleted": 0, "total": len(urls), "errors": 0}
        for i, url in enumerate(urls):
            url = url.strip()
            if not url:
                total["errors"] += 1
                continue
            try:
                if not url.startswith(("http://", "https://")):
                    url = "https://" + url
                if progress_fn:
                    progress_fn((i + 1) / len(urls), desc=f"Fetching {url[:50]}...")
                resp = requests.get(
                    url,
                    timeout=self.settings.website_timeout_seconds,
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                resp.raise_for_status()
                soup = BeautifulSoup(resp.text, "html.parser")
                for tag in soup(["script", "style", "nav", "footer", "header"]):
                    tag.decompose()
                text = soup.get_text(separator="\n", strip=True)
                if len(text) < 50:
                    total["errors"] += 1
                    continue
                result = self.ingest_text(text, source_name=url, origin="url_list")
                total["indexed"] += result.get("indexed", 0)
                total["skipped"] += result.get("skipped", 0)
                total["deleted"] += result.get("deleted", 0)
            except Exception as exc:
                logger.warning("Failed to ingest URL %s: %s", url, exc)
                total["errors"] += 1
        return total

    @traceable(run_type="chain", name="ingest_text")
    def ingest_text(self, text: str, source_name: str, origin: str = "text") -> dict[str, int]:
        vector_store = self._get_store()
        splitter = self._make_splitter()
        manifest = self._manifest.load()
        sources = manifest.setdefault("sources", {})

        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        existing = sources.get(source_name, {})
        if existing.get("hash") == content_hash:
            logger.info("Text %s is unchanged. Skipping.", source_name)
            return {"indexed": 0, "skipped": 1, "deleted": 0}

        deleted_count = 0
        if existing and existing.get("chunk_ids"):
            old_ids = existing["chunk_ids"]
            vector_store.delete(ids=old_ids)
            deleted_count += len(old_ids)
            logger.info("Deleted %d old chunks for text %s", len(old_ids), source_name)

        doc = Document(
            page_content=text,
            metadata={"source": source_name, "filename": source_name, "suffix": ".txt"},
        )
        chunks = splitter.split_documents([doc])
        if not chunks:
            return {"indexed": 0, "skipped": 1, "deleted": deleted_count}

        new_ids = vector_store.add_documents(chunks)
        sources[source_name] = {
            "hash": content_hash,
            "chunk_ids": new_ids,
            "origin": origin,
            "timestamp": time.time(),
        }
        self._manifest.save(manifest)
        logger.info("Indexed %d chunks for text %s", len(new_ids), source_name)
        return {"indexed": len(new_ids), "skipped": 0, "deleted": deleted_count}
