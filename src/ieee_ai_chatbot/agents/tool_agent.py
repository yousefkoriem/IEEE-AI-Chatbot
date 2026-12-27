"""ReAct tool-calling LangGraph RAG agent unified under BaseChatAgent."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware, ToolRetryMiddleware
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

try:
    from langchain_core.exceptions import ModelRateLimitError  # type: ignore[attr-defined]

    _FALLBACK_EXCEPTIONS: tuple[type[Exception], ...] = (ModelRateLimitError,)
except ImportError:  # pragma: no cover - langchain-core < 1.6 compatibility
    _FALLBACK_EXCEPTIONS = (Exception,)
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langsmith import Client as LangSmithClient
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from ..core.config import Settings, configure_langsmith, langsmith_status
from ..core.interfaces import BaseChatAgent
from ..core.text import message_text
from ..rag.retrievers import (
    FallbackRetrievalChain,
    LocalFileRetriever,
    PineconeRetriever,
    WebSearchRetriever,
)
from ..storage.vectorstores import get_vector_store
from .prompts import TOOL_AGENT_SYSTEM_PROMPT
from .tools import AgentToolFactory

logger = logging.getLogger(__name__)


class ToolCallingRAGAgent(BaseChatAgent):
    """LangGraph ReAct agent using dependency-injected tools and MemorySaver."""

    def __init__(
        self,
        settings: Settings,
        get_chunk_boosts=None,
        vectorstore: Any = None,
        *,
        tools: list[Any] | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.settings = settings
        self._system_prompt = system_prompt or TOOL_AGENT_SYSTEM_PROMPT
        configure_langsmith(settings)
        self.ls_client = LangSmithClient() if settings.langsmith_tracing else None
        self._vectorstore = vectorstore if vectorstore is not None else get_vector_store(settings)
        self._get_chunk_boosts = get_chunk_boosts or (lambda: {})
        self._retriever = FallbackRetrievalChain(
            [
                PineconeRetriever(self._vectorstore, settings, self._get_chunk_boosts),
                LocalFileRetriever(settings),
                WebSearchRetriever(settings),
            ]
        )
        self._memory = MemorySaver()
        self._primary_llm = self._build_llm(settings.chat_model)
        self._fallback_llm = self._build_llm(settings.chat_model_fallback or settings.chat_model)
        self._tools = (
            list(tools)
            if tools is not None
            else AgentToolFactory(
                self._retriever,
                self._fallback_llm,
                vtools_ou_code=settings.vtools_ou_code,
            ).build_tools()
        )
        self._rebuild_agent()

    def _build_llm(
        self,
        model_name: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatGoogleGenerativeAI:
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=self.settings.google_api_key,
            temperature=temperature if temperature is not None else self.settings.temperature,
            max_output_tokens=max_tokens if max_tokens is not None else self.settings.max_output_tokens,
            thinking_budget=getattr(self.settings, "thinking_budget", 0),
            max_retries=2,
        )

    def _rebuild_agent(self) -> None:
        model_with_fallback = self._primary_llm.with_fallbacks(
            [self._fallback_llm],
            exceptions_to_handle=_FALLBACK_EXCEPTIONS,
        )
        self._agent = create_agent(
            model=model_with_fallback,
            tools=self._tools,
            system_prompt=self._system_prompt,
            checkpointer=self._memory,
            middleware=[
                SummarizationMiddleware(self._fallback_llm, trigger=("messages", 20)),
                ToolRetryMiddleware(max_retries=3),
            ],
        )

    @staticmethod
    def _stream_item_text(item: Any) -> str | None:
        if isinstance(item, tuple):
            chunk = item[0]
            metadata = item[1] if len(item) > 1 else None
            if isinstance(metadata, dict):
                node = metadata.get("langgraph_node")
                if node is not None and node != "model":
                    return None
        else:
            chunk = item
        if not isinstance(chunk, (AIMessage, AIMessageChunk)):
            return None
        if getattr(chunk, "tool_calls", None):
            return None
        text = message_text(chunk)
        return text or None

    @staticmethod
    def _extract_final_ai_text(result: Any) -> str:
        if isinstance(result, dict) and "messages" in result:
            for msg in reversed(result["messages"]):
                if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
                    return message_text(msg)
        return message_text(result)

    def _build_messages(self, question: str, history_text: str) -> list[Any]:
        content = f"Conversation history:\n{history_text}\n\nQuestion:\n{question}" if history_text else question
        return [HumanMessage(content=content)]

    def _run_config(self, thread_id: str | None = None) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}

    @traceable(run_type="chain", name="tool_agent_answer")
    def answer(
        self,
        question: str,
        history_text: str = "",
        generate_suggestions: bool = False,
        *,
        thread_id: str | None = None,
    ) -> tuple[str, list[str], str, str, list[str], list[str]]:
        result = self._agent.invoke(
            {"messages": self._build_messages(question, history_text)},
            config=self._run_config(thread_id),
        )
        answer_text = self._extract_final_ai_text(result)
        run_tree = get_current_run_tree()
        run_id = str(run_tree.id) if run_tree else ""
        return answer_text, [], run_id, "Agent", [], []

    @traceable(run_type="chain", name="tool_agent_stream")
    def answer_stream(
        self,
        question: str,
        history_text: str = "",
        *,
        thread_id: str | None = None,
    ):
        run_tree = get_current_run_tree()
        run_id = str(run_tree.id) if run_tree else ""
        config = self._run_config(thread_id)
        messages = self._build_messages(question, history_text)
        full_text = ""

        try:
            for item in self._agent.stream(
                {"messages": messages},
                config=config,
                stream_mode="messages",
            ):
                chunk_text = self._stream_item_text(item)
                if chunk_text is None:
                    continue
                full_text += chunk_text
                yield chunk_text, [], run_id, "Agent", [], None, []
        except Exception as exc:
            logger.warning("Tool agent streaming failed, falling back to invoke: %s", exc)
            result = self._agent.invoke({"messages": messages}, config=config)
            full_text = self._extract_final_ai_text(result)
            yield full_text, [], run_id, "Agent", [], None, []

        yield "", [], run_id, "Agent", [], full_text, []

    async def answer_stream_async(
        self,
        question: str,
        history_text: str = "",
        *,
        thread_id: str | None = None,
    ):
        run_tree = get_current_run_tree()
        run_id = str(run_tree.id) if run_tree else ""
        config = self._run_config(thread_id)
        messages = self._build_messages(question, history_text)
        full_text = ""

        try:
            async for item in self._agent.astream(
                {"messages": messages},
                config=config,
                stream_mode="messages",
            ):
                chunk_text = self._stream_item_text(item)
                if chunk_text is None:
                    continue
                full_text += chunk_text
                yield chunk_text, [], run_id, "Agent", [], None, []
        except Exception as exc:
            logger.warning("Tool agent async streaming failed, falling back to sync: %s", exc)
            for item in self.answer_stream(question, history_text=history_text, thread_id=thread_id):
                yield item
            return

        yield "", [], run_id, "Agent", [], full_text, []

    def submit_feedback(self, run_id: str, score: float, comment: str = "") -> bool:
        if not self.ls_client or not run_id:
            return False
        try:
            self.ls_client.create_feedback(run_id, key="user_score", score=score, comment=comment)
            return True
        except Exception as exc:
            logger.warning("Failed to submit feedback to LangSmith: %s", exc)
            return False

    def set_temperature(self, value: float) -> None:
        self._primary_llm = self._build_llm(self.settings.chat_model, temperature=value)
        self._rebuild_agent()

    def set_max_tokens(self, value: int) -> None:
        self.settings.max_output_tokens = value
        self._primary_llm = self._build_llm(self.settings.chat_model, max_tokens=value)
        self._rebuild_agent()

    def set_system_prompt(self, prompt: str) -> None:
        self._system_prompt = prompt
        self._rebuild_agent()

    def status(self) -> dict[str, str]:
        ok, missing = self.settings.validate_required()
        return {
            "agent_mode": "tool",
            "ready": "yes" if ok else "no",
            "missing": ", ".join(missing) if missing else "none",
            "model": self.settings.chat_model,
            "fallback_model": self.settings.chat_model_fallback or "none",
            "tools": str(len(self._tools)),
            "embedding": self.settings.embedding_model,
            "pinecone_index": self.settings.pinecone_index_name,
            **{f"langsmith_{k}": v for k, v in langsmith_status(self.settings).items()},
        }
