"""Regression tests: SummarizationMiddleware output must not leak into streamed answers."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.checkpoint.memory import MemorySaver

from ieee_ai_chatbot.agents import ToolCallingRAGAgent
from ieee_ai_chatbot.core import Settings

LEAKED_SUMMARY = (
    "## SESSION INTENT\n\n"
    "Leaked summary\n\n"
    "## SUMMARY\n\n"
    "Details\n\n"
    "## ARTIFACTS\n\n"
    "None\n\n"
    "## NEXT STEPS\n\n"
    "None"
)

REAL_ANSWER = "I don't have information about a Computer Society chapter [KB]."


def _wrap_graph(graph) -> ToolCallingRAGAgent:
    agent = ToolCallingRAGAgent.__new__(ToolCallingRAGAgent)
    agent._agent = graph
    agent.settings = Settings.from_env()
    return agent


def test_tool_calling_agent_stream_excludes_summarization_middleware_output():
    class _FakeGraph:
        def stream(self, inputs, config=None, stream_mode=None):
            yield (
                AIMessageChunk(content=LEAKED_SUMMARY),
                {"langgraph_node": "SummarizationMiddleware.before_model"},
            )
            yield (
                AIMessageChunk(content=REAL_ANSWER),
                {"langgraph_node": "model"},
            )

    agent = _wrap_graph(_FakeGraph())
    streamed = "".join(chunk for chunk, *_ in agent.answer_stream("Tell me about Computer Society"))

    assert streamed == REAL_ANSWER
    for marker in ("## SESSION INTENT", "## SUMMARY", "## ARTIFACTS", "## NEXT STEPS"):
        assert marker not in streamed


def test_tool_calling_agent_stream_preserves_model_node_and_untagged_chunks():
    class _FakeGraph:
        def stream(self, inputs, config=None, stream_mode=None):
            yield (AIMessageChunk(content="Part 1 "), {"langgraph_node": "model"})
            yield (AIMessageChunk(content="Part 2"), {})

    agent = _wrap_graph(_FakeGraph())
    streamed = "".join(chunk for chunk, *_ in agent.answer_stream("Hello"))

    assert streamed == "Part 1 Part 2"


def test_real_create_agent_with_summarization_middleware_does_not_leak():
    model_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="Mohamed Sharaf is the Season 10 Chair."),
                AIMessage(content=REAL_ANSWER),
            ]
        )
    )
    summarizer_llm = GenericFakeChatModel(
        messages=iter([AIMessage(content=LEAKED_SUMMARY)])
    )
    graph = create_agent(
        model=model_llm,
        tools=[],
        system_prompt="You are the IEEE BSU assistant.",
        checkpointer=MemorySaver(),
        middleware=[
            SummarizationMiddleware(
                summarizer_llm,
                trigger=("messages", 2),
                keep=("messages", 1),
            ),
        ],
    )
    agent = _wrap_graph(graph)

    turn1 = "".join(
        chunk for chunk, *_ in agent.answer_stream("Who is the chairman?", thread_id="leak-test")
    )
    assert "Mohamed Sharaf" in turn1

    turn2 = "".join(
        chunk
        for chunk, *_ in agent.answer_stream(
            "Tell me about Computer Society",
            thread_id="leak-test",
        )
    )
    assert turn2 == REAL_ANSWER
    assert "## SESSION INTENT" not in turn2
    assert "Leaked summary" not in turn2
