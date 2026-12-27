"""Offline tests verifying the layered architecture and design patterns."""

from __future__ import annotations

import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from ieee_ai_chatbot.agents import (
    AgentFactory,
    AgentToolFactory,
    BaseChatAgent,
    RAGAgent,
    ToolCallingRAGAgent,
)
from ieee_ai_chatbot.container import AppContainer
from ieee_ai_chatbot.core import (
    BaseDocumentExtractor,
    BaseRetriever,
    BaseSearchProvider,
    BaseVectorStoreProvider,
    ConfigurationError,
    QuotaExceededError,
    RetrievalResult,
    Settings,
    UnsupportedDocumentError,
)
from ieee_ai_chatbot.interfaces.api import build_router
from ieee_ai_chatbot.rag import (
    DuckDuckGoSearchProvider,
    ExtractorRegistry,
    FallbackRetrievalChain,
    GoogleSearchProvider,
    LocalFileRetriever,
    PdfExtractor,
    PineconeRetriever,
    SearchProviderRegistry,
    SerpApiSearchProvider,
    TavilySearchProvider,
    WebSearchRetriever,
)
from ieee_ai_chatbot.services import RateLimiter
from ieee_ai_chatbot.storage import (
    BaseSQLiteRepository,
    ChatHistoryRepository,
    ChromaStoreProvider,
    FaissStoreProvider,
    PineconeStoreProvider,
    ShareRepository,
)


def _settings(tmp_path, **overrides) -> Settings:
    base = Settings.from_env()
    defaults = dict(
        chat_history_db_path=str(tmp_path / "test.db"),
        manifest_path=str(tmp_path / "manifest.json"),
        docs_pdf_dir=str(tmp_path / "pdf"),
        docs_ppt_dir=str(tmp_path / "ppt"),
        docs_doc_dir=str(tmp_path / "doc"),
        langsmith_tracing=False,
    )
    defaults.update(overrides)
    return replace(base, **defaults)


# ---------------------------------------------------------------------------
# Inheritance & ABC contracts
# ---------------------------------------------------------------------------

def test_inheritance_hierarchy():
    assert issubclass(RAGAgent, BaseChatAgent)
    assert issubclass(ToolCallingRAGAgent, BaseChatAgent)
    assert issubclass(ChatHistoryRepository, BaseSQLiteRepository)
    assert issubclass(ShareRepository, BaseSQLiteRepository)
    assert issubclass(PdfExtractor, BaseDocumentExtractor)
    assert issubclass(GoogleSearchProvider, BaseSearchProvider)
    assert issubclass(DuckDuckGoSearchProvider, BaseSearchProvider)
    assert issubclass(TavilySearchProvider, BaseSearchProvider)
    assert issubclass(SerpApiSearchProvider, BaseSearchProvider)
    assert issubclass(PineconeRetriever, BaseRetriever)
    assert issubclass(LocalFileRetriever, BaseRetriever)
    assert issubclass(WebSearchRetriever, BaseRetriever)
    assert issubclass(FallbackRetrievalChain, BaseRetriever)
    assert issubclass(PineconeStoreProvider, BaseVectorStoreProvider)
    assert issubclass(ChromaStoreProvider, BaseVectorStoreProvider)
    assert issubclass(FaissStoreProvider, BaseVectorStoreProvider)
    assert issubclass(QuotaExceededError, RuntimeError)


# ---------------------------------------------------------------------------
# Strategy registries
# ---------------------------------------------------------------------------

def test_extractor_registry_dispatches_and_rejects_unknown(tmp_path):
    md = tmp_path / "note.md"
    md.write_text("# IEEE BSU\nHello world", encoding="utf-8")
    registry = ExtractorRegistry.default()

    assert "IEEE BSU" in registry.extract(md)

    unknown = tmp_path / "archive.xyz"
    unknown.write_text("nope", encoding="utf-8")
    with pytest.raises(UnsupportedDocumentError):
        registry.extract(unknown)


def test_search_provider_registry_fallback():
    registry = SearchProviderRegistry.from_settings()
    assert isinstance(registry.get("duckduckgo"), DuckDuckGoSearchProvider)
    assert isinstance(registry.get("tavily"), TavilySearchProvider)
    assert isinstance(registry.get("serpapi"), SerpApiSearchProvider)
    assert isinstance(registry.get("nonexistent-provider"), GoogleSearchProvider)


# ---------------------------------------------------------------------------
# Chain of Responsibility
# ---------------------------------------------------------------------------

class _StubRetriever(BaseRetriever):
    def __init__(self, name: str, result: RetrievalResult):
        self.name = name
        self._result = result
        self.calls = 0

    def retrieve(self, question: str) -> RetrievalResult:
        self.calls += 1
        return self._result


def test_fallback_retrieval_chain_short_circuits_and_falls_through():
    doc = Document(page_content="Found in second stage")
    first = _StubRetriever("first", RetrievalResult(docs=[], confidence=""))
    second = _StubRetriever("second", RetrievalResult(docs=[doc], confidence="Local"))
    third = _StubRetriever("third", RetrievalResult(docs=[Document(page_content="Web")], confidence="Web Search"))

    chain = FallbackRetrievalChain([first, second, third])
    result = chain.retrieve("Who is chair?")

    assert result.docs == [doc]
    assert result.confidence == "Local"
    assert first.calls == 1
    assert second.calls == 1
    assert third.calls == 0


# ---------------------------------------------------------------------------
# SQLite repositories
# ---------------------------------------------------------------------------

def test_sqlite_repositories_share_base_and_persist(tmp_path):
    db_path = str(tmp_path / "shared.db")
    history = ChatHistoryRepository(db_path)
    shares = ShareRepository(db_path)

    conv_id = history.get_or_create_conversation("sess-1")
    history.auto_title(conv_id, "Who is the chair?")
    history.add_message(conv_id, "user", "Who is the chair?")
    history.add_message(conv_id, "assistant", "Mohamed Sharaf")
    assert len(history.get_history(conv_id)) == 2

    share_id = shares.create_share("Who is the chair?", "Mohamed Sharaf", ["ieee_sb_team.md"], "High")
    loaded = shares.get_share(share_id)
    assert loaded is not None
    assert loaded["answer"] == "Mohamed Sharaf"
    assert loaded["sources"] == ["ieee_sb_team.md"]


# ---------------------------------------------------------------------------
# Tool factory isolation & ToolCallingRAGAgent filtering
# ---------------------------------------------------------------------------

def test_agent_tool_factory_has_no_shared_global_state():
    class _FakeLLM:
        def invoke(self, prompt: str):
            return AIMessage(content="Follow-up 1\nFollow-up 2")

    r1 = _StubRetriever("r1", RetrievalResult(docs=[Document(page_content="Alpha doc", metadata={"source": "a.md"})]))
    r2 = _StubRetriever("r2", RetrievalResult(docs=[Document(page_content="Beta doc", metadata={"source": "b.md"})]))

    tools_1 = {t.name: t for t in AgentToolFactory(r1, _FakeLLM()).build_tools()}
    tools_2 = {t.name: t for t in AgentToolFactory(r2, _FakeLLM()).build_tools()}

    assert "Alpha doc" in tools_1["retrieve_knowledge_base"].invoke("q")
    assert "Beta doc" in tools_2["retrieve_knowledge_base"].invoke("q")
    assert "Alpha doc" in tools_1["retrieve_knowledge_base"].invoke("q")


def test_tool_calling_agent_filters_tool_messages_and_returns_ai_text():
    class _FakeGraph:
        def invoke(self, inputs, config=None):
            return {
                "messages": [
                    AIMessage(content="", tool_calls=[{"name": "retrieve_knowledge_base", "args": {"query": "chair"}, "id": "1"}]),
                    ToolMessage(content="RAW CHUNK DUMP", tool_call_id="1"),
                    AIMessage(content=[{"type": "text", "text": "Mohamed Sharaf [KB]."}]),
                ]
            }

        def stream(self, inputs, config=None, stream_mode=None):
            yield (ToolMessage(content="RAW CHUNK DUMP", tool_call_id="1"), {})
            yield (AIMessageChunk(content="", tool_calls=[]), {})
            yield (AIMessageChunk(content=[{"type": "text", "text": "Mohamed "}]), {})
            yield (AIMessageChunk(content=[{"type": "text", "text": "Sharaf [KB]."}]), {})

    agent = ToolCallingRAGAgent.__new__(ToolCallingRAGAgent)
    agent._agent = _FakeGraph()
    agent.settings = _settings_minimal()

    answer, *_ = agent.answer("Who is the chair?")
    assert answer == "Mohamed Sharaf [KB]."
    assert "RAW CHUNK DUMP" not in answer

    chunks = [c for c, *_ in agent.answer_stream("Who is the chair?")]
    assert "".join(chunks) == "Mohamed Sharaf [KB]."
    assert "RAW CHUNK DUMP" not in "".join(chunks)


def _settings_minimal() -> Settings:
    return Settings.from_env()


# ---------------------------------------------------------------------------
# AgentFactory & AppContainer
# ---------------------------------------------------------------------------

def test_agent_factory_selects_mode_and_rejects_unknown(tmp_path):
    settings = _settings(tmp_path, google_api_key="test-key", pinecone_api_key="test-pc")

    class _FakeVS:
        def similarity_search_with_score(self, question, k):
            return []

    rag = AgentFactory.create(settings, mode="rag", vectorstore=_FakeVS())
    tool = AgentFactory.create(settings, mode="tool", vectorstore=_FakeVS())
    assert isinstance(rag, RAGAgent)
    assert isinstance(tool, ToolCallingRAGAgent)

    with pytest.raises(ConfigurationError):
        AgentFactory.create(settings, mode="unknown-mode", vectorstore=_FakeVS())


def test_app_container_shares_single_agent_across_router(tmp_path):
    class _FakeAgent:
        def __init__(self):
            self.calls = 0

        def status(self):
            return {"ready": "yes", "agent_mode": "rag"}

        def answer(self, question, history_text="", generate_suggestions=False):
            self.calls += 1
            return "Shared answer", ["doc.md"], "r1", "High", [], ["c1"]

    fake_agent = _FakeAgent()
    settings = _settings(tmp_path)
    container = AppContainer.from_env(
        settings=settings,
        agent=fake_agent,
        rate_limiter=RateLimiter(max_requests=50, window_seconds=60),
    )

    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(build_router(container=container), prefix="/api/v1")
    client = TestClient(app)

    resp = client.post("/api/v1/chat", json={"message": "hello"})
    assert resp.status_code == 200
    assert resp.json()["answer"] == "Shared answer"
    assert fake_agent.calls == 1
    assert container.agent is fake_agent
