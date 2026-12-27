"""Abstract base classes defining contracts across architecture layers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from .models import RetrievalResult

if TYPE_CHECKING:
    from .config import Settings


class BaseDocumentExtractor(ABC):
    """Strategy interface for extracting plain text from a file format."""

    extensions: frozenset[str] = frozenset()

    @abstractmethod
    def extract(self, path: Path) -> str:
        """Extract normalized text content from *path*."""


class BaseSearchProvider(ABC):
    """Strategy interface for web search fallback providers."""

    name: str = ""

    @abstractmethod
    def search(
        self,
        question: str,
        max_results: int,
        timeout_seconds: int,
    ) -> list[Document]:
        """Return web search snippets as LangChain ``Document`` objects."""


class BaseRetriever(ABC):
    """Chain-of-responsibility handler returning documents for a question."""

    name: str = ""

    @abstractmethod
    def retrieve(self, question: str) -> RetrievalResult:
        """Retrieve relevant documents and a confidence label."""


class BaseVectorStoreProvider(ABC):
    """Factory strategy interface for constructing a vector store backend."""

    name: str = ""

    @abstractmethod
    def build(self, settings: Settings, embeddings: Embeddings) -> Any:
        """Build and return the configured vector store client."""


class BaseChatAgent(ABC):
    """Common contract shared by all chatbot agent implementations."""

    @abstractmethod
    def answer(
        self,
        question: str,
        history_text: str = "",
        generate_suggestions: bool = False,
    ) -> tuple[str, list[str], str, str, list[str], list[str]]:
        """Return ``(answer, sources, run_id, confidence, suggestions, chunk_ids)``."""

    @abstractmethod
    def answer_stream(
        self,
        question: str,
        history_text: str = "",
    ) -> Iterator[tuple[str, list[str], str, str, list[str], str | None, list[str]]]:
        """Yield streaming response tuples compatible with the Gradio UI."""

    @abstractmethod
    def answer_stream_async(
        self,
        question: str,
        history_text: str = "",
    ) -> AsyncIterator[tuple[str, list[str], str, str, list[str], str | None, list[str]]]:
        """Asynchronously yield streaming response tuples."""

    @abstractmethod
    def status(self) -> dict[str, str]:
        """Return diagnostic metadata for status panels and health endpoints."""

    @abstractmethod
    def submit_feedback(self, run_id: str, score: float, comment: str = "") -> bool:
        """Submit user feedback associated with *run_id*."""

    @abstractmethod
    def set_temperature(self, value: float) -> None:
        """Update generation temperature and rebuild underlying runnable if needed."""

    @abstractmethod
    def set_max_tokens(self, value: int) -> None:
        """Update maximum output tokens and rebuild underlying runnable if needed."""

    @abstractmethod
    def set_system_prompt(self, prompt: str) -> None:
        """Override the active system prompt (used by A/B experiments)."""
