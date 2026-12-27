"""Vector store provider strategies and factory (Pinecone, Chroma, FAISS)."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from ..core.config import Settings
from ..core.interfaces import BaseVectorStoreProvider
from .embeddings import build_embeddings

logger = logging.getLogger(__name__)


def ensure_index(settings: Settings) -> None:
    """Create the Pinecone index if missing, and validate dimension if it exists."""
    if settings.vector_store_type != "pinecone":
        return
    pc = Pinecone(api_key=settings.pinecone_api_key)
    try:
        existing_indexes = set(pc.list_indexes().names())
    except Exception:
        existing_indexes = {
            item["name"] for item in pc.list_indexes().to_dict().get("indexes", [])
        }
    if settings.pinecone_index_name in existing_indexes:
        description = pc.describe_index(settings.pinecone_index_name)
        index_dimension = (
            getattr(description, "dimension", None)
            if hasattr(description, "dimension")
            else description.get("dimension") if isinstance(description, dict) else None
        )
        if index_dimension is not None and int(index_dimension) != settings.pinecone_dimension:
            raise ValueError(
                "Pinecone index dimension mismatch: "
                f"index '{settings.pinecone_index_name}' is {index_dimension}, "
                f"but PINECONE_DIMENSION is {settings.pinecone_dimension}. "
                "Use a matching index or update PINECONE_DIMENSION / PINECONE_INDEX_NAME."
            )
        return
    pc.create_index(
        name=settings.pinecone_index_name,
        dimension=settings.pinecone_dimension,
        metric=settings.pinecone_metric,
        spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
    )


class PineconeStoreProvider(BaseVectorStoreProvider):
    name = "pinecone"

    def build(self, settings: Settings, embeddings: Embeddings) -> PineconeVectorStore:
        ensure_index(settings)
        return PineconeVectorStore(
            index_name=settings.pinecone_index_name,
            embedding=embeddings,
            namespace=settings.pinecone_namespace,
            pinecone_api_key=settings.pinecone_api_key,
        )


class ChromaStoreProvider(BaseVectorStoreProvider):
    name = "chroma"

    def build(self, settings: Settings, embeddings: Embeddings) -> Any:
        from langchain_chroma import Chroma

        persist_dir = settings.vector_store_chroma_dir or "./chroma_db"
        return Chroma(
            embedding_function=embeddings,
            persist_directory=persist_dir,
            collection_name=settings.pinecone_namespace or "default",
        )


class FaissStoreProvider(BaseVectorStoreProvider):
    name = "faiss"

    def build(self, settings: Settings, embeddings: Embeddings) -> Any:
        from langchain_community.vectorstores import FAISS

        persist_dir = settings.vector_store_chroma_dir or "./faiss_index"
        try:
            return FAISS.load_local(
                persist_dir,
                embeddings,
                allow_dangerous_deserialization=True,
            )
        except Exception:
            store = FAISS.from_texts(["__INIT_PLACEHOLDER__"], embeddings)
            try:
                placeholder_ids = list(store.index_to_docstore_id.values())
                if placeholder_ids:
                    store.delete(placeholder_ids)
            except Exception:
                pass
            store.save_local(persist_dir)
            return store


class VectorStoreFactory:
    """Registry-backed factory creating vector stores with Pinecone fallback."""

    def __init__(self, providers: dict[str, BaseVectorStoreProvider] | None = None) -> None:
        self._providers: dict[str, BaseVectorStoreProvider] = providers or {}

    @classmethod
    def default(cls) -> "VectorStoreFactory":
        factory = cls()
        factory.register(PineconeStoreProvider())
        factory.register(ChromaStoreProvider())
        factory.register(FaissStoreProvider())
        return factory

    def register(self, provider: BaseVectorStoreProvider) -> None:
        self._providers[provider.name.lower()] = provider

    def create(
        self,
        settings: Settings,
        embeddings: Embeddings | None = None,
    ) -> Any:
        store_type = (settings.vector_store_type or "pinecone").lower()
        emb = embeddings or build_embeddings(settings)
        provider = self._providers.get(store_type)
        if provider is not None and store_type != "pinecone":
            try:
                return provider.build(settings, emb)
            except ImportError:
                logger.warning("%s backend unavailable, falling back to Pinecone", store_type)
            except Exception as exc:
                logger.warning("%s init failed: %s, falling back to Pinecone", store_type, exc)
        return self._providers["pinecone"].build(settings, emb)


_DEFAULT_FACTORY = VectorStoreFactory.default()


def get_vector_store(settings: Settings) -> Any:
    return _DEFAULT_FACTORY.create(settings)
