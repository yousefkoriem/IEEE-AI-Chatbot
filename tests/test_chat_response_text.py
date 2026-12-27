"""Regression tests: LangChain v1 content blocks must not leak into answers.

langchain-core >= 1.0 returns ``AIMessage.content`` as a list of content
blocks. Stringifying that content (e.g. ``str(response.content)``) renders the
raw block dictionaries into the chat answer, so the extraction helpers in
``ieee_ai_chatbot.chat`` must flatten blocks into plain text.
"""

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from langchain_core.messages import AIMessage, AIMessageChunk

from ieee_ai_chatbot.chat import RAGAgent, _extract_text, _message_text
from ieee_ai_chatbot.prompts import PromptConfig


EXPECTED_ANSWER = (
    "I don't have that information in my current knowledge base. "
    "Please check the official IEEE Beni Suef channels or contact the branch directly."
)

# The exact shape returned by Gemini 2.5 through langchain-google-genai 4.x:
# text parts split mid-sentence, plus a thought-signature part.
CORRUPTED_BLOCKS = [
    {"type": "text", "text": "I don", "index": 0},
    {"type": "text", "text": "'t have that information in my current knowledge base. "
                              "Please check the official IEEE Beni", "index": 0},
    {"type": "text", "text": " Suef channels or contact the branch directly.", "index": 0},
    {"type": "text", "text": "", "extras": {"signature": "EqQBCqEBAVjVB3uvoFUnWvGHtzjp7YadJcVE8M9DDuYmaDoDxlOTIyRPF6Qjy9sqxxXd3M1x61F3HleTJ+MBcXGrouEGzVLGBaEv6/NpUU6v8qOCr77LtIHbfrw2aoFhg1XvIN3XeukwXL/XLBfWEMUgVWdBhsHUVTKpKU/msfqi7OJvMQt/6JrlVEwgYv6OMtmPFpCYbDiY9o7jzlVLVuZeXSYhEYc="}, "index": 0},
]


class _VectorStore:
    def similarity_search_with_score(self, question, k):
        return []


class _LocalRetriever:
    def search(self, *args, **kwargs):
        return []


class _FakeAgent:
    """Fake compiled agent that replays canned content blocks.

    ``invoke`` matches ``create_agent`` (a state dict whose last message is the
    answer). ``stream`` matches ``stream_mode="messages"`` tuples.
    """

    def __init__(self, chunks=None, message=None):
        self._chunks = list(chunks or [])
        self._message = message

    def stream(self, inputs, config=None, stream_mode=None):
        for chunk in self._chunks:
            yield (chunk, {})

    def invoke(self, inputs, config=None):
        if self._message is None:
            raise RuntimeError("invoke is not available in this test")
        return {"messages": [self._message]}


def _agent(graph):
    agent = RAGAgent.__new__(RAGAgent)
    agent.settings = SimpleNamespace(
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
    agent._agent = graph
    agent._suggestion_agent = graph
    agent._system_prompt = "system prompt"
    agent._prompt_config = PromptConfig()
    agent._vectorstore = _VectorStore()
    agent._local_retriever = _LocalRetriever()
    agent._get_chunk_boosts = lambda: {}
    return agent


def test_extract_text_flattens_content_blocks():
    assert _extract_text(CORRUPTED_BLOCKS) == EXPECTED_ANSWER


def test_extract_text_keeps_plain_strings_unchanged():
    assert _extract_text("plain answer") == "plain answer"
    assert _extract_text("") == ""
    assert _extract_text(None) == ""


def test_extract_text_ignores_non_text_blocks():
    blocks = [
        {"type": "reasoning", "reasoning": {"type": "reasoning_text", "text": "hidden"}},
        {"type": "text", "text": "visible"},
    ]
    assert _extract_text(blocks) == "visible"


def test_message_text_reads_blocks_from_a_real_message():
    message = AIMessage(content=CORRUPTED_BLOCKS)
    assert _message_text(message) == EXPECTED_ANSWER


def test_answer_returns_plain_text_instead_of_block_dicts():
    agent = _agent(_FakeAgent(message=AIMessage(content=CORRUPTED_BLOCKS)))

    answer, _sources, _run_id, _confidence, _suggestions, _chunk_ids = agent.answer(
        "Who is the chairman?"
    )

    assert answer == EXPECTED_ANSWER
    assert "{" not in answer and "'type'" not in answer


def test_answer_stream_yields_plain_text_chunks():
    chunks = [
        AIMessageChunk(content=[{"type": "text", "text": "I don", "index": 0}]),
        AIMessageChunk(content=[{"type": "text", "text": "'t have that information in my current knowledge base. "
                                                          "Please check the official IEEE Beni", "index": 0}]),
        AIMessageChunk(content=[{"type": "text", "text": " Suef channels or contact the branch directly.", "index": 0}]),
        AIMessageChunk(content=[{"type": "text", "text": "", "extras": {"signature": "sig"}, "index": 0}]),
    ]
    agent = _agent(_FakeAgent(chunks=chunks))

    parts = []
    for chunk, *_rest in agent.answer_stream("Who is the chairman?"):
        parts.append(chunk)

    assert "".join(parts) == EXPECTED_ANSWER
    assert not any("'type'" in part for part in parts)


def test_followup_suggestions_split_on_real_newlines():
    agent = _agent(_FakeAgent(message=AIMessage(content=[
        {"type": "text", "text": "Who is the branch chairman?\n", "index": 0},
        {"type": "text", "text": "What events are planned this season?", "index": 0},
    ])))

    suggestions = agent._generate_followup_suggestions("q", "a", "context")

    assert suggestions == ["Who is the branch chairman?", "What events are planned this season?"]
