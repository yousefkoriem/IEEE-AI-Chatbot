"""Knowledge base inspection, source listing, deletion, and chunk search service."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Callable

from ..core.config import Settings
from ..storage.manifest import ManifestStore
from ..storage.vectorstores import get_vector_store

logger = logging.getLogger(__name__)


class KnowledgeBaseStatsService:
    """Queries the ingestion manifest and vector store for admin diagnostics."""

    def __init__(
        self,
        settings: Settings,
        *,
        manifest_store: ManifestStore | None = None,
        vector_store_factory: Callable[[Settings], Any] | None = None,
    ) -> None:
        self.settings = settings
        self._manifest = manifest_store or ManifestStore(settings.manifest_path)
        self._vector_store_factory = vector_store_factory or get_vector_store

    def get_kb_stats(self) -> dict[str, Any]:
        manifest = self._manifest.load()
        sources = manifest.get("sources", {})

        total_chunks = 0
        origins: dict[str, int] = {"local": 0, "upload": 0, "website": 0}
        source_names: list[str] = []

        for source_id, metadata in sources.items():
            total_chunks += len(metadata.get("chunk_ids", []))
            origin = metadata.get("origin", "local")
            origins[origin] = origins.get(origin, 0) + 1
            source_names.append(f"{source_id} ({origin})")

        mtime = self._manifest.last_modified()
        last_sync = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S") if mtime else "Never"

        return {
            "total_sources": len(sources),
            "total_chunks": total_chunks,
            "origins": origins,
            "last_sync": last_sync,
            "source_names": sorted(source_names),
        }

    def list_all_sources(self) -> list[dict[str, Any]]:
        sources = self._manifest.load().get("sources", {})
        results = [
            {
                "id": source_id,
                "origin": metadata.get("origin", "local"),
                "chunk_count": len(metadata.get("chunk_ids", [])),
                "hash": metadata.get("hash", "")[:12],
            }
            for source_id, metadata in sources.items()
        ]
        results.sort(key=lambda r: r["origin"])
        return results

    def delete_source(self, source_id: str) -> bool:
        manifest = self._manifest.load()
        sources = manifest.get("sources", {})
        metadata = sources.get(source_id)
        if not metadata:
            logger.warning("Source %s not found in manifest.", source_id)
            return False

        chunk_ids = metadata.get("chunk_ids", [])
        if chunk_ids:
            try:
                vector_store = self._vector_store_factory(self.settings)
                vector_store.delete(ids=chunk_ids)
                logger.info("Deleted %d chunks for source %s", len(chunk_ids), source_id)
            except Exception as exc:
                logger.error("Failed to delete chunks from vector store: %s", exc)
                return False

        sources.pop(source_id, None)
        self._manifest.save(manifest)
        return True

    def search_chunks(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        if not query.strip():
            return []
        try:
            vector_store = self._vector_store_factory(self.settings)
            results = vector_store.similarity_search_with_score(query, k=top_k)
            return [
                {
                    "score": round(score, 4),
                    "source": doc.metadata.get("source", "unknown"),
                    "filename": doc.metadata.get("filename", "unknown"),
                    "content": doc.page_content,
                    "preview": doc.page_content[:200],
                }
                for doc, score in results
            ]
        except Exception as exc:
            logger.error("Search failed: %s", exc)
            return []

    def get_source_chunks(self, source_id: str, max_chunks: int = 20) -> list[dict[str, Any]]:
        metadata = self._manifest.load().get("sources", {}).get(source_id)
        if not metadata:
            return []
        chunk_ids = metadata.get("chunk_ids", [])[:max_chunks]
        if not chunk_ids:
            return []
        try:
            vector_store = self._vector_store_factory(self.settings)
            results = vector_store.get(ids=chunk_ids)
            return [
                {
                    "chunk_id": doc.metadata.get("chunk_id", "unknown"),
                    "content": doc.page_content,
                    "preview": doc.page_content[:150],
                }
                for doc in results
            ]
        except Exception as exc:
            logger.error("Failed to fetch chunks: %s", exc)
            return []


def get_kb_stats(settings: Settings) -> dict[str, Any]:
    return KnowledgeBaseStatsService(settings).get_kb_stats()


def list_all_sources(settings: Settings) -> list[dict[str, Any]]:
    return KnowledgeBaseStatsService(settings).list_all_sources()


def delete_source(settings: Settings, source_id: str) -> bool:
    return KnowledgeBaseStatsService(settings).delete_source(source_id)


def search_chunks(settings: Settings, query: str, top_k: int = 10) -> list[dict[str, Any]]:
    return KnowledgeBaseStatsService(settings).search_chunks(query, top_k=top_k)


def get_source_chunks(settings: Settings, source_id: str, max_chunks: int = 20) -> list[dict[str, Any]]:
    return KnowledgeBaseStatsService(settings).get_source_chunks(source_id, max_chunks=max_chunks)
