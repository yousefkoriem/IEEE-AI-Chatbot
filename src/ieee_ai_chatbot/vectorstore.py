"""Compatibility shim — implementations moved to ``ieee_ai_chatbot.storage``."""

from .storage.embeddings import ResilientGoogleEmbeddings
from .storage.embeddings import build_embeddings as _build_embeddings
from .storage.vectorstores import (
    ChromaStoreProvider,
    FaissStoreProvider,
    PineconeStoreProvider,
    VectorStoreFactory,
    ensure_index,
    get_vector_store,
)

__all__ = [
    "ChromaStoreProvider",
    "FaissStoreProvider",
    "PineconeStoreProvider",
    "ResilientGoogleEmbeddings",
    "VectorStoreFactory",
    "_build_embeddings",
    "ensure_index",
    "get_vector_store",
]
