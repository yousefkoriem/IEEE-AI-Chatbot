"""Pinecone vector store integration with caching, query expansion, dedup, and branch boosting."""

import hashlib
import logging
import re
import threading
import time
from collections import OrderedDict
from typing import Any

from pinecone import Pinecone

from config.settings import settings
from rag.embeddings import GeminiEmbeddings

logger = logging.getLogger(__name__)

_BRANCH_SOURCE_MARKERS = ("ieee_sb_team", "ieee-mangment.vercel.app", "raw text input")
_BRANCH_TEXT_MARKERS = ("beni suef", "beni-suef", "ieee bns", "ieee bsu")
_BRANCH_SOURCE_BOOST = 0.12
_CACHE_TTL_SECONDS = 300.0
_CACHE_MAXSIZE = 256


def _expand_query(query: str) -> str:
    """Expand branch terminology synonyms to improve semantic recall."""
    q = (query or "").strip()
    if not q:
        return q
    lower = q.lower()
    additions: list[str] = []

    if any(term in lower for term in ("high board", "highboard", "الهاي بورد", "هاي بورد")):
        additions.append(
            "Leadership Board Chair Vice Chair Secretary Treasurer Web Master IEEE Beni Suef"
        )
    elif any(term in lower for term in ("board", "البورد")):
        additions.append(
            "IEEE Beni Suef Leadership Board Technical Committees Operational Committees"
        )
    if any(term in lower for term in ("رئيس الفرع", "تشيرمان", "رئيس ieee")):
        additions.append("Chairman Chair IEEE Beni Suef Student Branch")
    if any(term in lower for term in ("اللجان", "لجان")):
        additions.append("Technical Committees Operational Committees IEEE Beni Suef")

    if not additions:
        return q
    return f"{q} ({' '.join(additions)})"


def _is_branch_metadata(metadata: dict[str, Any]) -> bool:
    source_meta = " ".join(
        str(metadata.get(k, "")).lower() for k in ("filename", "source", "url")
    )
    if any(marker in source_meta for marker in _BRANCH_SOURCE_MARKERS):
        return True
    text_sample = str(metadata.get("text", ""))[:400].lower()
    return any(marker in text_sample for marker in _BRANCH_TEXT_MARKERS)


class PineconeStore:
    """Manages the Pinecone vector index for document storage and retrieval."""

    def __init__(self, embeddings: GeminiEmbeddings | None = None):
        self.pc = Pinecone(api_key=settings.pinecone_api_key)
        self.index = self.pc.Index(settings.pinecone_index_name)
        self.namespace = settings.pinecone_namespace or "default"
        self.embeddings = embeddings or GeminiEmbeddings()
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, int, float], tuple[float, list[dict[str, Any]]]] = OrderedDict()

    def _cache_get(self, key: tuple[str, int, float]) -> list[dict[str, Any]] | None:
        now = time.monotonic()
        with self._cache_lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                self._cache.pop(key, None)
                return None
            self._cache.move_to_end(key)
            return value

    def _cache_set(self, key: tuple[str, int, float], value: list[dict[str, Any]]) -> None:
        with self._cache_lock:
            self._cache[key] = (time.monotonic() + _CACHE_TTL_SECONDS, value)
            self._cache.move_to_end(key)
            while len(self._cache) > _CACHE_MAXSIZE:
                self._cache.popitem(last=False)

    def _cache_clear(self) -> None:
        with self._cache_lock:
            self._cache.clear()

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def add_documents(
        self,
        documents: list[dict[str, Any]],
        batch_size: int = 50,
    ) -> int:
        """Embed and upsert documents into Pinecone."""
        texts = [doc["text"] for doc in documents]
        vectors_upserted = 0

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_docs = documents[i : i + batch_size]
            batch_embeddings = self.embeddings.embed_documents(batch_texts)

            records = []
            for doc, embedding in zip(batch_docs, batch_embeddings):
                vec_id = doc.get(
                    "id",
                    hashlib.md5(doc["text"].encode()).hexdigest(),
                )
                metadata = {
                    "text": doc["text"][:40_000],
                    "source": doc.get("source", ""),
                    "category": doc.get("category", ""),
                    "title": doc.get("title", ""),
                    "page": doc.get("page", 0),
                }
                records.append({"id": vec_id, "values": embedding, "metadata": metadata})

            self.index.upsert(vectors=records, namespace=self.namespace)
            vectors_upserted += len(records)
            logger.info("Upserted batch %d–%d (%d vectors)", i, i + len(records), vectors_upserted)

        self._cache_clear()
        return vectors_upserted

    def delete_documents(self, ids: list[str]) -> None:
        """Remove vectors by ID."""
        self.index.delete(ids=ids, namespace=self.namespace)
        self._cache_clear()
        logger.info("Deleted %d vectors", len(ids))

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        score_threshold: float = 0.15,
    ) -> list[dict[str, Any]]:
        """Embed *query* and return deduplicated, branch-boosted top-k matches."""
        cache_key = (re.sub(r"\s+", " ", query or "").strip().casefold(), k, score_threshold)
        if cache_key[0]:
            cached = self._cache_get(cache_key)
            if cached is not None:
                logger.info("Cache hit for query: %.60s", query)
                return cached

        expanded_query = _expand_query(query)
        query_embedding = self.embeddings.embed_query(expanded_query)
        fetch_k = max(k * 3, 15)

        response = self.index.query(
            vector=query_embedding,
            top_k=fetch_k,
            include_metadata=True,
            namespace=self.namespace,
        )

        seen_content: set[str] = set()
        candidates: list[dict[str, Any]] = []
        for match in response.get("matches", []):
            raw_score = float(match["score"])
            if raw_score < score_threshold:
                continue
            metadata = match.get("metadata", {})
            text = str(metadata.get("text", ""))
            content_key = re.sub(r"\s+", " ", text).strip().casefold()
            if not content_key or content_key in seen_content:
                continue
            seen_content.add(content_key)

            boosted_score = raw_score + (_BRANCH_SOURCE_BOOST if _is_branch_metadata(metadata) else 0.0)
            candidates.append(
                {
                    "text": text,
                    "source": metadata.get("filename") or metadata.get("source", ""),
                    "category": metadata.get("category", ""),
                    "title": metadata.get("title", ""),
                    "score": round(boosted_score, 4),
                    "id": match["id"],
                }
            )

        candidates.sort(key=lambda item: item["score"], reverse=True)
        results = candidates[:k]
        if cache_key[0]:
            self._cache_set(cache_key, results)

        logger.info(
            "Query returned %d unique results (fetch_k=%d, threshold=%.2f)",
            len(results),
            fetch_k,
            score_threshold,
        )
        return results

    # ------------------------------------------------------------------
    # Admin / status
    # ------------------------------------------------------------------

    def get_index_stats(self) -> dict[str, Any]:
        """Return vector count and namespace info for the status panel."""
        stats = self.index.describe_index_stats()
        return {
            "total_vectors": stats.get("total_vector_count", 0),
            "dimension": stats.get("dimension", 0),
            "namespaces": stats.get("namespaces", {}),
            "index_name": settings.pinecone_index_name,
        }
