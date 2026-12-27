"""Typed data transfer objects shared across layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document


@dataclass(slots=True)
class RetrievalResult:
    """Output of a retriever stage or fallback retrieval chain."""

    docs: list[Document] = field(default_factory=list)
    confidence: str = ""

    def as_tuple(self) -> tuple[list[Document], str]:
        return self.docs, self.confidence


@dataclass(slots=True)
class AnswerResult:
    """Structured result returned by chat agents."""

    answer: str
    sources: list[str] = field(default_factory=list)
    run_id: str = ""
    confidence: str = ""
    suggestions: list[str] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)

    def as_tuple(self) -> tuple[str, list[str], str, str, list[str], list[str]]:
        return (
            self.answer,
            self.sources,
            self.run_id,
            self.confidence,
            self.suggestions,
            self.chunk_ids,
        )


@dataclass(slots=True)
class IngestResult:
    """Summary counters produced by document and website ingestion routines."""

    indexed: int = 0
    skipped: int = 0
    deleted: int = 0
    total: int = 0
    errors: int = 0

    def as_dict(self, *, total_key: str | None = None, include_errors: bool = False) -> dict[str, int]:
        payload: dict[str, int] = {
            "indexed": self.indexed,
            "skipped": self.skipped,
            "deleted": self.deleted,
        }
        if total_key:
            payload[total_key] = self.total
        if include_errors:
            payload["errors"] = self.errors
        return payload


@dataclass(slots=True)
class StreamEvent:
    """Single chunk yielded while streaming an agent response."""

    text: str
    sources: list[str] = field(default_factory=list)
    run_id: str = ""
    confidence: str = ""
    suggestions: list[str] = field(default_factory=list)
    final_answer: str | None = None
    chunk_ids: list[str] = field(default_factory=list)

    def as_tuple(self) -> tuple[str, list[str], str, str, list[str], str | None, list[str]]:
        return (
            self.text,
            self.sources,
            self.run_id,
            self.confidence,
            self.suggestions,
            self.final_answer,
            self.chunk_ids,
        )
