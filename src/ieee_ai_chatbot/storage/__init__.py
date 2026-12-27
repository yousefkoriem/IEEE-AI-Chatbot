"""Storage layer: SQLite repositories, manifest store, embeddings, and vector stores."""

from .chat_history import ChatHistoryManager, ChatHistoryRepository
from .embeddings import ResilientGoogleEmbeddings, build_embeddings
from .manifest import ManifestStore, load_manifest, save_manifest, sha256_file
from .sharing import ShareManager, ShareRepository
from .sqlite_base import BaseSQLiteRepository
from .vectorstores import (
    ChromaStoreProvider,
    FaissStoreProvider,
    PineconeStoreProvider,
    VectorStoreFactory,
    ensure_index,
    get_vector_store,
)

__all__ = [
    "BaseSQLiteRepository",
    "ChatHistoryManager",
    "ChatHistoryRepository",
    "ChromaStoreProvider",
    "FaissStoreProvider",
    "ManifestStore",
    "PineconeStoreProvider",
    "ResilientGoogleEmbeddings",
    "ShareManager",
    "ShareRepository",
    "VectorStoreFactory",
    "build_embeddings",
    "ensure_index",
    "get_vector_store",
    "load_manifest",
    "save_manifest",
    "sha256_file",
]
