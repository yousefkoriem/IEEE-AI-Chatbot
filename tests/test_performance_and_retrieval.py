"""Offline tests for response-quality and latency optimizations."""

from __future__ import annotations

import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from langchain_core.documents import Document
from langchain_core.messages import AIMessageChunk

from ieee_ai_chatbot.agents import RAGAgent
from ieee_ai_chatbot.agents.prompts import PromptConfig
from ieee_ai_chatbot.rag import (
    PineconeRetriever,
    TTLCache,
    expand_query,
    is_trivial_greeting,
)


def test_is_trivial_greeting():
    for msg in ("hi", "Hello!", "hey", "thanks", "مرحبا", "السلام عليكم", "شكرا"):
        assert is_trivial_greeting(msg) is True, msg
    for msg in ("Who is the chairman?", "hi who is chair of IEEE?", "What committees exist?"):
        assert is_trivial_greeting(msg) is False, msg


def test_expand_query_expands_branch_synonyms():
    assert "Leadership Board" in expand_query("Who are the High Board members?")
    assert "Leadership Board" in expand_query("الهاي بورد")
    assert "Technical Committees" in expand_query("Who is on the board?")
    assert "Chairman" in expand_query("مين رئيس الفرع؟")
    assert expand_query("What is machine learning?") == "What is machine learning?"


def test_ttl_cache_hit_and_expiry():
    cache = TTLCache(maxsize=2, ttl_seconds=0.05)
    cache.set("a", 1)
    assert cache.get("a") == 1
    cache.set("b", 2)
    cache.set("c", 3)
    assert cache.get("a") is None  # evicted LRU
    time.sleep(0.06)
    assert cache.get("b") is None  # expired


def test_pinecone_retriever_caches_and_boosts_branch_docs():
    ext_doc = Document(
        page_content="IEEE Region 8 committee officers list",
        metadata={"filename": "https://ieeer8.org/category/committee/", "chunk_id": "ext"},
    )
    branch_doc = Document(
        page_content="# IEEE Beni Suef Student Branch\n## Leadership Board (High Board)\nChair: Mohamed Sharaf",
        metadata={"filename": "ieee_sb_team.md", "chunk_id": "team"},
    )

    class _VS:
        def __init__(self):
            self.calls = 0

        def similarity_search_with_score(self, q, k):
            self.calls += 1
            return [(ext_doc, 0.61), (branch_doc, 0.57)]

    settings = SimpleNamespace(
        retriever_k=2,
        retriever_fetch_k=10,
        retriever_min_score=0.15,
        feedback_boost_enabled=False,
        feedback_boost_factor=0.3,
        query_expansion_enabled=True,
        branch_source_boost=0.12,
        retrieval_cache_ttl_seconds=60,
    )
    vs = _VS()
    retriever = PineconeRetriever(vs, settings)

    r1 = retriever.retrieve("Who are the High Board members?")
    r2 = retriever.retrieve("  who are the high board members? ")
    assert vs.calls == 1
    assert r1.docs[0].metadata["filename"] == "ieee_sb_team.md"
    assert r1.confidence == "High"
    assert r2.docs == r1.docs


def test_rag_agent_greeting_fast_path_skips_vectorstore():
    class _VS:
        def __init__(self):
            self.calls = 0

        def similarity_search_with_score(self, q, k):
            self.calls += 1
            return []

    agent = RAGAgent.__new__(RAGAgent)
    agent.settings = SimpleNamespace(
        greeting_fast_path_enabled=True,
        retriever_k=3,
        retriever_fetch_k=5,
        retriever_min_score=0.15,
        feedback_boost_enabled=False,
        feedback_boost_factor=0.3,
        local_retrieval_enabled=False,
        local_retrieval_max_results=3,
        local_retrieval_min_score=0.3,
        internet_fallback_enabled=False,
    )
    vs = _VS()
    agent._vectorstore = vs
    agent._local_retriever = SimpleNamespace(search=lambda *a, **kw: [])
    agent._get_chunk_boosts = lambda: {}

    docs, conf = agent._retrieve_docs("Hello!")
    assert docs == [] and conf == ""
    assert vs.calls == 0


def test_rag_agent_stream_skips_followups_by_default():
    calls = {"suggestions": 0}

    class _FakeGraph:
        def stream(self, inputs, stream_mode=None):
            yield (AIMessageChunk(content="Mohamed Sharaf."), {})

    agent = RAGAgent.__new__(RAGAgent)
    agent.settings = SimpleNamespace(
        greeting_fast_path_enabled=True,
        stream_generate_suggestions=False,
        retriever_k=3,
        retriever_fetch_k=5,
        retriever_min_score=0.15,
        feedback_boost_enabled=False,
        feedback_boost_factor=0.3,
        local_retrieval_enabled=False,
        local_retrieval_max_results=3,
        local_retrieval_min_score=0.3,
        internet_fallback_enabled=False,
    )
    agent._agent = _FakeGraph()
    agent._prompt_config = PromptConfig()
    agent._vectorstore = SimpleNamespace(similarity_search_with_score=lambda q, k: [])
    agent._local_retriever = SimpleNamespace(search=lambda *a, **kw: [])
    agent._get_chunk_boosts = lambda: {}
    agent._generate_followup_suggestions = lambda *a, **kw: calls.__setitem__("suggestions", calls["suggestions"] + 1) or []

    chunks = list(agent.answer_stream("Who is the chairman?"))
    assert "".join(c[0] for c in chunks) == "Mohamed Sharaf."
    assert calls["suggestions"] == 0
