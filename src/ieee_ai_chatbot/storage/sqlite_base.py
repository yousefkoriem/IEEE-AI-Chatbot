"""Shared Template Method base class for thread-safe SQLite repositories."""

from __future__ import annotations

import sqlite3
import threading
from abc import ABC, abstractmethod
from pathlib import Path


class BaseSQLiteRepository(ABC):
    """Manages thread-local WAL SQLite connections and schema initialization."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path if db_path == ":memory:" else str(Path(db_path).resolve())
        self._local = threading.local()
        self._init_schema(self._get_conn())

    def _get_conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self._db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    def _ensure_initialized(self) -> None:
        self._init_schema(self._get_conn())

    @abstractmethod
    def _init_schema(self, conn: sqlite3.Connection) -> None:
        """Create tables and indexes owned by this repository."""
