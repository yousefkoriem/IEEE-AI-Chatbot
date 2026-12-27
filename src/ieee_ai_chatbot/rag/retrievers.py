"""Retrieval strategies, caching, query expansion, and Chain of Responsibility pipeline."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..core.config import Settings
from ..core.interfaces import BaseRetriever
from ..core.models import RetrievalResult
from .extractors import ExtractorRegistry
from .web_search import search_web_snippets

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset(
    "a an the is are was were be been being have has had do does did "
    "will would shall should may might can could of in to for on with "
    "at by from as into through during before after above below between "
    "out off over under again further then once that this these those "
    "i me my we us our you your he him his she her it its they them their "
    "what which who whom how when where why not no nor so if or and but "
    "than too very just about also back even still already yet".split()
)

_GREETING_PATTERN = re.compile(
    r"^\s*(?:"
    r"hi|hello|hey|yo|sup|hiya|good\s+(?:morning|afternoon|evening)|"
    r"thanks|thank\s+you|thx|ty|ok|okay|cool|great|bye|goodbye|see\s+you|"
    r"سلام|السلام\s*عليكم|اهلا|أهلا|مرحبا|مرحباً|ازيك|إزيك|عامل\s*ايه|"
    r"صباح\s+الخير|مساء\s+الخير|شكرا|شكراً|مع\s+السلامة"
    r")[\s!.,؟?😊👋🙏]*$",
    re.IGNORECASE,
)

_BRANCH_SOURCE_MARKERS = ("ieee_sb_team", "ieee-mangment.vercel.app", "raw text input")
_BRANCH_TEXT_MARKERS = ("beni suef", "beni-suef", "ieee bns", "ieee bsu")


def is_trivial_greeting(question: str) -> bool:
    """Return True for short greetings/thanks that do not need KB retrieval."""
    cleaned = (question or "").strip()
    if not cleaned or len(cleaned) > 40:
        return False
    return bool(_GREETING_PATTERN.match(cleaned))


def expand_query(question: str) -> str:
    """Expand branch-specific synonyms to improve semantic recall."""
    q = (question or "").strip()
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


def _is_branch_document(doc: Document) -> bool:
    source_meta = " ".join(
        str(doc.metadata.get(key, "")).lower() for key in ("filename", "source", "url")
    )
    if any(marker in source_meta for marker in _BRANCH_SOURCE_MARKERS):
        return True
    text_sample = doc.page_content[:400].lower()
    return any(marker in text_sample for marker in _BRANCH_TEXT_MARKERS)


class TTLCache:
    """Thread-safe bounded LRU cache with per-entry TTL expiry."""

    def __init__(self, maxsize: int = 256, ttl_seconds: float = 300.0) -> None:
        self._maxsize = max(1, maxsize)
        self._ttl_seconds = float(ttl_seconds)
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    def get(self, key: str) -> Any | None:
        if self._ttl_seconds <= 0:
            return None
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            return value

    def set(self, key: str, value: Any) -> None:
        if self._ttl_seconds <= 0:
            return
        expires_at = time.monotonic() + self._ttl_seconds
        with self._lock:
            self._entries[key] = (expires_at, value)
            self._entries.move_to_end(key)
            while len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9\u0600-\u06FF]+", text.lower())
    return [t for t in tokens if len(t) > 2 and t not in _STOPWORDS]


def _keyword_overlap_score(query_tokens: list[str], chunk_text: str) -> float:
    if not query_tokens:
        return 0.0
    chunk_tokens = set(re.findall(r"[a-zA-Z0-9\u0600-\u06FF]+", chunk_text.lower()))
    if not chunk_tokens:
        return 0.0
    matches = sum(1 for t in query_tokens if t in chunk_tokens)
    return matches / len(query_tokens)


def _fuzzy_score(question: str, chunk_text: str) -> float:
    q_lower = question.lower()
    sentences = [s.strip() for s in chunk_text.split(".") if len(s.strip()) > 10]
    if not sentences:
        return SequenceMatcher(None, q_lower, chunk_text[:500].lower()).ratio()
    return max(SequenceMatcher(None, q_lower, s.lower()).ratio() for s in sentences[:20])


def _combined_score(question: str, chunk_text: str, query_tokens: list[str]) -> float:
    return 0.7 * _keyword_overlap_score(query_tokens, chunk_text) + 0.3 * _fuzzy_score(
        question, chunk_text
    )


class PineconeRetriever(BaseRetriever):
    """Primary semantic retriever with TTL cache, query expansion, dedup, and branch boosting."""

    name = "pinecone"

    def __init__(
        self,
        vectorstore: Any,
        settings: Settings,
        get_chunk_boosts: Callable[[], dict[str, float]] | None = None,
        cache: TTLCache | None = None,
    ) -> None:
        self._vectorstore = vectorstore
        self._settings = settings
        self._get_chunk_boosts = get_chunk_boosts or (lambda: {})
        ttl = float(getattr(settings, "retrieval_cache_ttl_seconds", 0) or 0)
        self._cache = cache if cache is not None else (TTLCache(maxsize=256, ttl_seconds=ttl) if ttl > 0 else None)

    def retrieve(self, question: str) -> RetrievalResult:
        try:
            cache_key = re.sub(r"\s+", " ", question or "").strip().casefold()
            if self._cache is not None and cache_key:
                cached = self._cache.get(cache_key)
                if cached is not None:
                    return cached

            query_text = (
                expand_query(question)
                if getattr(self._settings, "query_expansion_enabled", False)
                else question
            )
            branch_boost = float(getattr(self._settings, "branch_source_boost", 0.0) or 0.0)
            base_k = max(self._settings.retriever_k, self._settings.retriever_fetch_k)
            fetch_k = max(base_k, 12) if branch_boost > 0 else base_k

            raw_results = self._vectorstore.similarity_search_with_score(query_text, k=fetch_k)

            # Deduplicate normalized chunk content before applying top-k truncation.
            unique_results: list[tuple[Document, float]] = []
            seen_content: set[str] = set()
            for doc, score in raw_results:
                content_key = re.sub(r"\s+", " ", doc.page_content).strip().casefold()
                if not content_key or content_key in seen_content:
                    continue
                seen_content.add(content_key)
                unique_results.append((doc, float(score)))
                if branch_boost <= 0 and len(unique_results) >= self._settings.retriever_k:
                    break

            filtered = [
                (doc, score)
                for doc, score in unique_results
                if score >= self._settings.retriever_min_score
            ]
            if not filtered:
                return RetrievalResult()

            if branch_boost > 0:
                filtered = [
                    (doc, score + branch_boost if _is_branch_document(doc) else score)
                    for doc, score in filtered
                ]
                filtered.sort(key=lambda item: item[1], reverse=True)
                filtered = filtered[: self._settings.retriever_k]

            if self._settings.feedback_boost_enabled:
                boosts = self._get_chunk_boosts()
                if boosts:
                    factor = self._settings.feedback_boost_factor
                    filtered = [
                        (
                            doc,
                            score
                            * (1 + factor * max(boosts.get(doc.metadata.get("chunk_id", ""), 0.0), 0)),
                        )
                        for doc, score in filtered
                    ]
                    filtered.sort(key=lambda item: item[1], reverse=True)

            docs = [doc for doc, _ in filtered]
            best_score = max(score for _, score in filtered)
            if best_score >= 0.65:
                confidence = "High"
            elif best_score >= 0.55:
                confidence = "Medium"
            else:
                confidence = "Low"
            result = RetrievalResult(docs=docs, confidence=confidence)
            if self._cache is not None and cache_key:
                self._cache.set(cache_key, result)
            return result
        except Exception:
            logger.exception("Pinecone retriever failed for question: %.100s", question)
            return RetrievalResult()


class LocalFileRetriever(BaseRetriever):
    """Offline keyword + fuzzy retriever scanning local document directories."""

    name = "local"

    def __init__(
        self,
        settings: Settings,
        extractor_registry: ExtractorRegistry | None = None,
    ) -> None:
        self._settings = settings
        self._extractors = extractor_registry or ExtractorRegistry.default()
        self._search_roots = [
            Path(settings.docs_pdf_dir),
            Path(settings.docs_ppt_dir),
            Path(settings.docs_doc_dir),
        ]
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    def retrieve(self, question: str) -> RetrievalResult:
        if not self._settings.local_retrieval_enabled:
            return RetrievalResult()
        try:
            docs = self.search(
                question,
                max_results=self._settings.local_retrieval_max_results,
                min_score=self._settings.local_retrieval_min_score,
            )
            return RetrievalResult(docs=docs, confidence="Local") if docs else RetrievalResult()
        except Exception:
            logger.exception("Local retrieval failed for question: %.100s", question)
            return RetrievalResult()

    def search(
        self,
        question: str,
        max_results: int = 3,
        min_score: float = 0.3,
    ) -> list[Document]:
        if not question.strip():
            return []
        query_tokens = _tokenize(question)
        if not query_tokens:
            return []

        supported = self._extractors.supported_extensions
        candidates: list[tuple[Document, float]] = []
        for root in self._search_roots:
            if not root.exists():
                continue
            for file_path in root.rglob("*"):
                if not file_path.is_file() or file_path.suffix.lower() not in supported:
                    continue
                try:
                    text = self._extractors.extract(file_path)
                except Exception:
                    logger.debug("Could not extract text from %s", file_path)
                    continue
                if not text.strip():
                    continue
                for chunk_text in self._splitter.split_text(text):
                    score = _combined_score(question, chunk_text, query_tokens)
                    if score >= min_score:
                        doc = Document(
                            page_content=chunk_text,
                            metadata={
                                "source": str(file_path.resolve()),
                                "filename": file_path.name,
                                "suffix": file_path.suffix.lower(),
                                "origin": "local",
                            },
                        )
                        candidates.append((doc, score))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in candidates[:max_results]]


class WebSearchRetriever(BaseRetriever):
    """Optional web search fallback stage."""

    name = "web"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def retrieve(self, question: str) -> RetrievalResult:
        if not self._settings.internet_fallback_enabled:
            return RetrievalResult()
        try:
            docs = search_web_snippets(
                question=question,
                max_results=self._settings.web_search_results,
                timeout_seconds=self._settings.web_search_timeout_seconds,
                settings=self._settings,
            )
            return (
                RetrievalResult(docs=docs, confidence="Web Search")
                if docs
                else RetrievalResult(docs=[], confidence="None")
            )
        except Exception:
            logger.exception("Web search fallback failed for question: %.100s", question)
            return RetrievalResult(docs=[], confidence="None")


class FallbackRetrievalChain(BaseRetriever):
    """Chain of Responsibility executing retrievers in order until one yields docs."""

    name = "fallback_chain"

    def __init__(self, retrievers: Sequence[BaseRetriever]) -> None:
        self._retrievers = list(retrievers)

    def retrieve(self, question: str) -> RetrievalResult:
        last_confidence = ""
        for retriever in self._retrievers:
            result = retriever.retrieve(question)
            if result.docs:
                return result
            if result.confidence:
                last_confidence = result.confidence
        return RetrievalResult(docs=[], confidence=last_confidence)


# Backward-compatible alias
LocalRetriever = LocalFileRetriever
