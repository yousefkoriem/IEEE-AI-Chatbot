"""Integration tests across wired components (offline, no API keys).

These build the real router, real history manager, real rate limiter, and the
real ingestion pipeline, replacing only the external boundaries (LLM/vector DB)
with in-memory fakes.
"""

import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from fastapi.testclient import TestClient

from ieee_ai_chatbot.api import build_api
from ieee_ai_chatbot.chat_history import ChatHistoryManager
from ieee_ai_chatbot.config import Settings
from ieee_ai_chatbot.ingest import _load_manifest, ingest_files, ingest_text, sync_local_docs
from ieee_ai_chatbot.rate_limiter import RateLimiter

pytestmark = pytest.mark.integration


class FakeAgent:
    """Minimal stand-in for RAGAgent with the answer contract used by the API."""

    def __init__(self, answer_text="Integration answer"):
        self.answer_text = answer_text
        self.calls = []

    def status(self):
        return {"model": "fake-model", "ready": True, "vector_store": "fake"}

    def answer(self, message, history_text="", generate_suggestions=False):
        self.calls.append({"message": message, "history": history_text})
        return (
            self.answer_text,
            ["doc-1"],
            "run-1",
            "High",
            ["A follow-up"],
            [("doc-1", 0.9)],
        )


class FakeVectorStore:
    def __init__(self):
        self.docs = {}
        self.deleted = []
        self.added_ids = []
        self._counter = 0

    def add_documents(self, documents, ids=None):
        if ids is None:
            ids = []
            for _ in documents:
                self._counter += 1
                ids.append(f"auto-{self._counter}")
        for doc_id, doc in zip(ids, documents):
            self.docs[doc_id] = doc
        self.added_ids.extend(ids)
        return list(ids)

    def delete(self, ids):
        self.deleted.extend(ids)
        for doc_id in ids:
            self.docs.pop(doc_id, None)


def _settings(tmp_path) -> Settings:
    base = Settings.from_env()
    return replace(
        base,
        chat_history_db_path=str(tmp_path / "history.db"),
        manifest_path=str(tmp_path / "manifest.json"),
        docs_pdf_dir=str(tmp_path / "docs"),
        docs_ppt_dir=str(tmp_path / "docs_ppt"),
        docs_doc_dir=str(tmp_path / "docs_doc"),
        chunk_size=1200,
        chunk_overlap=150,
    )


def _client(tmp_path, agent=None, rate_limiter=None):
    settings = _settings(tmp_path)
    history = ChatHistoryManager(settings.chat_history_db_path)
    app = build_api(
        settings=settings,
        agent=agent or FakeAgent(),
        chat_history_mgr=history,
        rate_limiter=rate_limiter or RateLimiter(max_requests=100, window_seconds=60),
    )
    return TestClient(app), history


# ---------------------------------------------------------------------------
# API + persistence integration
# ---------------------------------------------------------------------------


def test_health_and_status_shape(tmp_path):
    client, _ = _client(tmp_path)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    status = client.get("/status")
    assert status.status_code == 200
    assert status.json()["status"]["ready"] is True


def test_stateless_chat_does_not_persist(tmp_path):
    agent = FakeAgent()
    client, history = _client(tmp_path, agent=agent)

    response = client.post(
        "/chat",
        json={"message": "What is IEEE?", "history": [{"role": "user", "content": "Hi"}]},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Integration answer"
    assert body["sources"] == ["doc-1"]
    assert body["confidence"] == "High"
    assert body["run_id"] == "run-1"
    assert agent.calls[0]["history"] == "user: Hi"

    assert history.get_history(history.get_or_create_conversation("default")) == []


def test_session_chat_history_and_delete_flow(tmp_path):
    client, _ = _client(tmp_path)

    first = client.post("/chat/session", json={"message": "First", "session_key": "user-1"})
    second = client.post("/chat/session", json={"message": "Second", "session_key": "user-1"})
    assert first.status_code == second.status_code == 200

    history = client.get("/chat/history/user-1")
    assert history.status_code == 200
    messages = history.json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert [m["content"] for m in messages] == [
        "First",
        "Integration answer",
        "Second",
        "Integration answer",
    ]

    deleted = client.delete("/chat/history/user-1")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] == 1

    cleared = client.get("/chat/history/user-1").json()["messages"]
    assert cleared == []


def test_rate_limit_returns_429(tmp_path):
    client, _ = _client(tmp_path, rate_limiter=RateLimiter(max_requests=1, window_seconds=60))

    assert client.post("/chat", json={"message": "One"}).status_code == 200
    assert client.post("/chat", json={"message": "Two"}).status_code == 429


# ---------------------------------------------------------------------------
# Ingestion -> vector store integration
# ---------------------------------------------------------------------------


def _write_docs(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "board.md").write_text("# Board\n\nChairman: Mohamed Sharaf\n", encoding="utf-8")
    (docs / "about.html").write_text(
        "<html><body><h1>About</h1><p>IEEE Beni Suef Student Branch.</p></body></html>",
        encoding="utf-8",
    )
    return docs


def test_sync_local_docs_indexes_skips_and_prunes(tmp_path, monkeypatch):
    monkeypatch.setattr("ieee_ai_chatbot.ingest.get_vector_store", lambda _s: store)
    store = FakeVectorStore()
    settings = _settings(tmp_path)
    docs = _write_docs(tmp_path)

    first = sync_local_docs(settings)
    assert first["indexed"] == 2
    assert first["total_files"] == 2
    stored_after_first = set(store.docs)
    assert stored_after_first

    second = sync_local_docs(settings)
    assert second["indexed"] == 0
    assert second["skipped"] == 2
    assert set(store.docs) == stored_after_first

    (docs / "board.md").write_text("# Board\n\nChairman: Amr Hassan\n", encoding="utf-8")
    third = sync_local_docs(settings)
    assert third["indexed"] == 1
    assert third["deleted"] >= 1

    (docs / "about.html").unlink()
    fourth = sync_local_docs(settings)
    assert fourth["total_files"] == 1
    assert fourth["deleted"] >= 1
    from pathlib import Path

    manifest = _load_manifest(Path(settings.manifest_path))
    assert str((docs / "about.html").resolve()) not in manifest["sources"]


def test_ingest_files_skips_unsupported_and_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("ieee_ai_chatbot.ingest.get_vector_store", lambda _s: FakeVectorStore())
    settings = _settings(tmp_path)

    unsupported = tmp_path / "notes.txt"
    unsupported.write_text("plain", encoding="utf-8")

    result = ingest_files(settings, [str(unsupported), str(tmp_path / "missing.md")])
    assert result == {"indexed": 0, "skipped": 2, "deleted": 0}


def test_ingest_text_is_idempotent_and_reindexes_on_change(tmp_path, monkeypatch):
    monkeypatch.setattr("ieee_ai_chatbot.ingest.get_vector_store", lambda _s: store)
    store = FakeVectorStore()
    settings = _settings(tmp_path)

    first = ingest_text(settings, "Faculty of Engineering at Beni Suef.", source_name="text-1")
    assert first["indexed"] >= 1

    same = ingest_text(settings, "Faculty of Engineering at Beni Suef.", source_name="text-1")
    assert same["indexed"] == 0
    assert same["skipped"] == 1

    changed = ingest_text(settings, "Updated content about the branch.", source_name="text-1")
    assert changed["indexed"] >= 1
    assert changed["deleted"] >= 1


# ---------------------------------------------------------------------------
# Retrieval integration (extends the unit-level fake vector store patterns)
# ---------------------------------------------------------------------------


def test_retrieval_prefers_remote_then_falls_back(tmp_path):
    from types import SimpleNamespace

    from langchain_core.documents import Document

    from ieee_ai_chatbot.chat import RAGAgent

    class Store:
        def __init__(self, results):
            self.results = results
            self.calls = []

        def similarity_search_with_score(self, question, k):
            self.calls.append((question, k))
            return self.results

    class Local:
        def __init__(self, docs):
            self.docs = docs
            self.calls = 0

        def search(self, *args, **kwargs):
            self.calls += 1
            return self.docs

    def agent(remote, local):
        instance = RAGAgent.__new__(RAGAgent)
        instance.settings = SimpleNamespace(
            retriever_k=3,
            retriever_fetch_k=5,
            retriever_min_score=0.15,
            feedback_boost_enabled=False,
            feedback_boost_factor=0.3,
            local_retrieval_enabled=True,
            local_retrieval_max_results=3,
            local_retrieval_min_score=0.3,
            internet_fallback_enabled=False,
        )
        instance._vectorstore = Store(remote)
        instance._local_retriever = Local(local)
        instance._get_chunk_boosts = lambda: {}
        return instance

    remote_doc = Document(page_content="Remote answer", metadata={"chunk_id": "r1"})
    local_doc = Document(page_content="Local answer", metadata={"chunk_id": "l1"})

    remote_agent = agent([(remote_doc, 0.9)], [local_doc])
    docs, confidence = remote_agent._retrieve_docs("question")
    assert [doc.page_content for doc in docs] == ["Remote answer"]
    assert confidence == "High"
    assert remote_agent._local_retriever.calls == 0

    fallback_agent = agent([], [local_doc])
    docs, confidence = fallback_agent._retrieve_docs("question")
    assert [doc.page_content for doc in docs] == ["Local answer"]
    assert confidence == "Local"
    assert fallback_agent._local_retriever.calls == 1

    filtered_agent = agent([(remote_doc, 0.01)], [local_doc])
    docs, _ = filtered_agent._retrieve_docs("question")
    assert [doc.page_content for doc in docs] == ["Local answer"]
