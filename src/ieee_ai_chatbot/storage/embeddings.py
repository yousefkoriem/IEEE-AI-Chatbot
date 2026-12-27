"""Gemini embedding wrapper with automatic model fallback."""

from __future__ import annotations

import logging

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from ..core.config import Settings

logger = logging.getLogger(__name__)


class ResilientGoogleEmbeddings(Embeddings):
    """Embedding wrapper that falls back to an alternate model on NOT_FOUND errors."""

    def __init__(
        self,
        primary_model: str,
        api_key: str,
        fallback_model: str,
        output_dimensionality: int,
    ) -> None:
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.api_key = api_key
        self.output_dimensionality = output_dimensionality
        self._primary = GoogleGenerativeAIEmbeddings(
            model=self.primary_model,
            google_api_key=self.api_key,
            output_dimensionality=self.output_dimensionality,
        )
        self._fallback = GoogleGenerativeAIEmbeddings(
            model=self.fallback_model,
            google_api_key=self.api_key,
            output_dimensionality=self.output_dimensionality,
        )

    @staticmethod
    def _should_fallback(error: Exception) -> bool:
        message = str(error).lower()
        return "not_found" in message or "not found" in message

    def embed_query(self, text: str) -> list[float]:
        try:
            return self._primary.embed_query(text)
        except Exception as error:
            if not self._should_fallback(error):
                raise
            logger.warning("Primary embedding model failed, using fallback: %s", error)
            return self._fallback.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            return self._primary.embed_documents(texts)
        except Exception as error:
            if not self._should_fallback(error):
                raise
            logger.warning("Primary embedding model failed, using fallback: %s", error)
            return self._fallback.embed_documents(texts)


def build_embeddings(settings: Settings) -> ResilientGoogleEmbeddings:
    return ResilientGoogleEmbeddings(
        primary_model=settings.embedding_model,
        api_key=settings.google_api_key,
        fallback_model=settings.embedding_model_fallback,
        output_dimensionality=settings.pinecone_dimension,
    )
