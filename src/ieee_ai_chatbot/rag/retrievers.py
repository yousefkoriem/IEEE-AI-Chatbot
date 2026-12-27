"""Retrieval strategies and Chain of Responsibility fallback pipeline."""

from __future__ import annotations

import logging
import re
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
    """Primary semantic retriever with deduplication, filtering, and feedback boosting."""

    name = "pinecone"

    def __init__(
        self,
        vectorstore: Any,
        settings: Settings,
        get_chunk_boosts: Callable[[], dict[str, float]] | None = None,
    ) -> None:
        self._vectorstore = vectorstore
        self._settings = settings
        self._get_chunk_boosts = get_chunk_boosts or (lambda: {})

    def retrieve(self, question: str) -> RetrievalResult:
        try:
            raw_results = self._vectorstore.similarity_search_with_score(
                question,
                k=max(self._settings.retriever_k, self._settings.retriever_fetch_k),
            )
            unique_results: list[tuple[Document, float]] = []
            seen_content: set[str] = set()
            for doc, score in raw_results:
                content_key = re.sub(r"\s+", " ", doc.page_content).strip().casefold()
                if not content_key or content_key in seen_content:
                    continue
                seen_content.add(content_key)
                unique_results.append((doc, score))
                if len(unique_results) >= self._settings.retriever_k:
                    break

            if unique_results:
                logger.debug(
                    "Pinecone returned %d unique chunks for '%.60s', scores: %s (min_score=%.2f)",
                    len(unique_results),
                    question,
                    [s for _, s in unique_results],
                    self._settings.retriever_min_score,
                )

            filtered = [
                (doc, score)
                for doc, score in unique_results
                if score >= self._settings.retriever_min_score
            ]
            if not filtered:
                return RetrievalResult()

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
            return RetrievalResult(docs=docs, confidence=confidence)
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
            return RetrievalResult(docs=docs, confidence="Web Search") if docs else RetrievalResult(docs=[], confidence="None")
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
