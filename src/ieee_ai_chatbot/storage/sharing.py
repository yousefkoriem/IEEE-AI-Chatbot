"""SQLite repository for shareable Q&A answer links."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import time

from .sqlite_base import BaseSQLiteRepository

logger = logging.getLogger(__name__)


class ShareRepository(BaseSQLiteRepository):
    """Persists shareable answer snapshots in SQLite."""

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS shared_answers (
                share_id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources TEXT,
                confidence TEXT,
                created_at REAL NOT NULL
            )"""
        )
        conn.commit()

    def create_share(
        self,
        question: str,
        answer: str,
        sources: list[str] | None = None,
        confidence: str = "",
    ) -> str:
        raw = f"{question}:{answer}:{time.time()}"
        share_id = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
        conn = self._get_conn()
        conn.execute(
            "INSERT OR IGNORE INTO shared_answers (share_id, question, answer, sources, confidence, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (share_id, question, answer, "\n".join(sources or []), confidence, time.time()),
        )
        conn.commit()
        return share_id

    def get_share(self, share_id: str) -> dict | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT share_id, question, answer, sources, confidence, created_at "
            "FROM shared_answers WHERE share_id = ?",
            (share_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "share_id": row["share_id"],
            "question": row["question"],
            "answer": row["answer"],
            "sources": row["sources"].split("\n") if row["sources"] else [],
            "confidence": row["confidence"] or "",
            "created_at": row["created_at"],
        }


# Backward-compatible alias
ShareManager = ShareRepository
