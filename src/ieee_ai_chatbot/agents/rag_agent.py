"""Deterministic RAG agent using FallbackRetrievalChain + model-only LangChain agent."""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import Client as LangSmithClient
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from ..core.config import Settings, configure_langsmith, langsmith_status
from ..core.exceptions import QuotaExceededError
from ..core.interfaces import BaseChatAgent
from ..core.models import AnswerResult
from ..core.text import extract_text, message_text
from ..rag.retrievers import (
    FallbackRetrievalChain,
    LocalFileRetriever,
    PineconeRetriever,
    WebSearchRetriever,
    is_trivial_greeting,
)
from ..storage.vectorstores import get_vector_store
from .prompts import build_prompt_config, build_system_prompt, build_user_prompt

logger = logging.getLogger(__name__)

SUGGESTION_SYSTEM_PROMPT = (
    "You are a helpful assistant that suggests follow-up questions. "
    "Keep each suggestion under 60 characters."
)


class _LocalRetrieverAdapter(LocalFileRetriever):
    """Wraps an injected legacy ``_local_retriever`` object exposing ``.search()``."""

    def __init__(self, inner: Any, settings: Settings) -> None:
        self._inner = inner
        self._settings = settings

    def search(self, question: str, max_results: int = 3, min_score: float = 0.3):
        return self._inner.search(question, max_results=max_results, min_score=min_score)


class RAGAgent(BaseChatAgent):
    """Default RAG agent running Pinecone -> Local -> Web retrieval before generation."""

    def __init__(self, settings: Settings, get_chunk_boosts=None, vectorstore: Any = None) -> None:
        self.settings = settings
        self._prompt_config = build_prompt_config(settings)
        self._system_prompt = build_system_prompt(settings)
        self._fallback_model = settings.chat_model_fallback.strip()
        configure_langsmith(settings)
        self.ls_client = LangSmithClient() if settings.langsmith_tracing else None
        self._vectorstore = vectorstore if vectorstore is not None else get_vector_store(settings)
        self._local_retriever = LocalFileRetriever(settings)
        self._get_chunk_boosts = get_chunk_boosts or (lambda: {})
        self._retrieval_chain = self._build_retrieval_chain()
        self._llm = self._build_llm(settings.chat_model)
        self._fallback_llm: ChatGoogleGenerativeAI | None = None
        self._fallback_agent = None
        self._rebuild_agents()

    def _build_retrieval_chain(self) -> FallbackRetrievalChain:
        local = self._local_retriever
        if not isinstance(local, LocalFileRetriever):
            local = _LocalRetrieverAdapter(local, self.settings)
        return FallbackRetrievalChain(
            [
                PineconeRetriever(self._vectorstore, self.settings, self._get_chunk_boosts),
                local,
                WebSearchRetriever(self.settings),
            ]
        )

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
        )

    def _build_agent(self, llm: ChatGoogleGenerativeAI, system_prompt: str):
        return create_agent(model=llm, tools=[], system_prompt=system_prompt)

    def _rebuild_agents(self) -> None:
        self._agent = self._build_agent(self._llm, self._system_prompt)
        self._suggestion_agent = self._build_agent(self._llm, SUGGESTION_SYSTEM_PROMPT)
        self._fallback_agent = None

    def _ensure_fallback_agent(self):
        if self._fallback_agent is None:
            if self._fallback_llm is None:
                self._fallback_llm = self._build_llm(self._fallback_model)
            self._fallback_agent = self._build_agent(self._fallback_llm, self._system_prompt)
        return self._fallback_agent

    def set_temperature(self, value: float) -> None:
        self._llm = self._build_llm(
            self.settings.chat_model,
            temperature=value,
            max_tokens=self.settings.max_output_tokens,
        )
        self._rebuild_agents()

    def set_max_tokens(self, value: int) -> None:
        self.settings.max_output_tokens = value
        self._llm = self._build_llm(self.settings.chat_model, max_tokens=value)
        self._rebuild_agents()

    def set_system_prompt(self, prompt: str) -> None:
        self._system_prompt = prompt
        self._rebuild_agents()

    @staticmethod
    def _is_quota_error(error: Exception) -> bool:
        message = str(error).lower()
        return "resource_exhausted" in message or "429" in message or "quota" in message

    @staticmethod
    def _extract_retry_delay_seconds(error_text: str) -> int:
        patterns = [
            r"retry in\s+([0-9]+(?:\.[0-9]+)?)s",
            r"retrydelay':\s*'([0-9]+)s'",
        ]
        lowered = error_text.lower()
        for pattern in patterns:
            match = re.search(pattern, lowered)
            if match:
                try:
                    return max(0, int(float(match.group(1))))
                except ValueError:
                    return 0
        return 0

    def _complete(self, agent, prompt: str) -> str:
        result = agent.invoke({"messages": [HumanMessage(content=prompt)]})
        return message_text(result["messages"][-1])

    @staticmethod
    def _stream_item_text(item: Any) -> str | None:
        chunk = item[0] if isinstance(item, tuple) else item
        if not isinstance(chunk, (AIMessage, AIMessageChunk)):
            return None
        return message_text(chunk)

    @traceable(run_type="llm", name="invoke_llm")
    def _invoke_with_retry_and_fallback(self, prompt: str) -> str:
        try:
            return self._complete(self._agent, prompt)
        except Exception as first_error:
            if not self._is_quota_error(first_error):
                raise
            logger.warning("Quota error on primary model: %s", first_error)

            retry_cap = max(0, self.settings.chat_quota_retry_seconds)
            suggested_wait = self._extract_retry_delay_seconds(str(first_error))
            wait_seconds = min(suggested_wait, retry_cap) if retry_cap else 0
            if wait_seconds > 0:
                logger.info("Retrying after %ds wait...", wait_seconds)
                time.sleep(wait_seconds)
                try:
                    return self._complete(self._agent, prompt)
                except Exception as retry_error:
                    if not self._is_quota_error(retry_error):
                        raise
                    logger.warning("Retry also hit quota: %s", retry_error)
                    first_error = retry_error

            if self._fallback_model and self._fallback_model != self.settings.chat_model:
                logger.info("Switching to fallback model: %s", self._fallback_model)
                try:
                    return self._complete(self._ensure_fallback_agent(), prompt)
                except Exception as fallback_error:
                    logger.exception("Fallback model also failed: %s", fallback_error)

            raise QuotaExceededError(
                "Model quota exceeded. Reduce request rate, switch to a lower-cost model, "
                "or increase quota. Consider setting CHAT_MODEL=gemini-2.5-flash-lite."
            ) from first_error

    @staticmethod
    def _build_labeled_context(docs: list) -> str:
        chunks = [
            f"[Source: {doc.metadata.get('filename', 'unknown')}]\n{doc.page_content}"
            for doc in docs
        ]
        return "\n\n---\n\n".join(chunks)

    def _annotate_citations(self, answer_text: str, docs: list) -> tuple[str, list[dict]]:
        return answer_text, []

    def answer_result(
        self,
        question: str,
        history_text: str = "",
        generate_suggestions: bool = False,
    ) -> AnswerResult:
        docs, confidence = self._retrieve_docs(question)
        sources = list(dict.fromkeys(str(doc.metadata.get("filename", "unknown")) for doc in docs))
        chunk_ids_used = [
            str(doc.metadata.get("chunk_id", ""))
            for doc in docs
            if doc.metadata.get("chunk_id")
        ]
        context = self._build_labeled_context(docs)
        prompt = build_user_prompt(
            question=question,
            history_text=history_text,
            context=context,
            prompt_config=self._prompt_config,
        )
        answer_text = self._invoke_with_retry_and_fallback(prompt)
        html_answer, _ = self._annotate_citations(answer_text, docs)

        run_tree = get_current_run_tree()
        run_id = str(run_tree.id) if run_tree else ""
        suggestions = (
            self._generate_followup_suggestions(question, answer_text, context)
            if generate_suggestions and answer_text.strip()
            else []
        )
        return AnswerResult(
            answer=html_answer,
            sources=sources,
            run_id=run_id,
            confidence=confidence,
            suggestions=suggestions,
            chunk_ids=chunk_ids_used,
        )

    @traceable(run_type="chain", name="rag_answer")
    def answer(
        self,
        question: str,
        history_text: str = "",
        generate_suggestions: bool = False,
    ) -> tuple[str, list[str], str, str, list[str], list[str]]:
        return self.answer_result(
            question,
            history_text=history_text,
            generate_suggestions=generate_suggestions,
        ).as_tuple()

    def _generate_followup_suggestions(self, question: str, answer: str, context: str) -> list[str]:
        try:
            suggestion_prompt = (
                "Based on this Q&A, suggest exactly 2 short follow-up questions "
                "the user might ask next. Return only the questions, one per line, "
                "without numbering or bullets.\n\n"
                f"User: {question}\n"
                f"Assistant: {answer}\n\n"
                f"Context: {context[:800]}"
            )
            suggestion_text = self._complete(self._suggestion_agent, suggestion_prompt)
            return [s.strip() for s in suggestion_text.strip().split("\n") if s.strip()][:3]
        except Exception as exc:
            logger.warning("Failed to generate follow-up suggestions: %s", exc)
            return []

    @traceable(run_type="chain", name="rag_answer_stream")
    def answer_stream(self, question: str, history_text: str = ""):
        docs, confidence = self._retrieve_docs(question)
        sources = list(dict.fromkeys(str(doc.metadata.get("filename", "unknown")) for doc in docs))
        chunk_ids_used = [
            str(doc.metadata.get("chunk_id", ""))
            for doc in docs
            if doc.metadata.get("chunk_id")
        ]
        context = self._build_labeled_context(docs)
        prompt = build_user_prompt(
            question=question,
            history_text=history_text,
            context=context,
            prompt_config=self._prompt_config,
        )

        run_tree = get_current_run_tree()
        run_id = str(run_tree.id) if run_tree else ""

        full_text = ""
        try:
            for item in self._agent.stream(
                {"messages": [HumanMessage(content=prompt)]},
                stream_mode="messages",
            ):
                chunk_text = self._stream_item_text(item)
                if chunk_text is None:
                    continue
                full_text += chunk_text
                yield chunk_text, sources, run_id, confidence, [], None, chunk_ids_used
        except Exception as error:
            logger.warning("Streaming failed, falling back to synchronous invoke: %s", error)
            answer_text = self._invoke_with_retry_and_fallback(prompt)
            full_text = answer_text
            yield answer_text, sources, run_id, confidence, [], None, chunk_ids_used

        suggestions = (
            self._generate_followup_suggestions(question, full_text, context)
            if getattr(self.settings, "stream_generate_suggestions", False) and full_text.strip()
            else []
        )
        html_answer, _ = self._annotate_citations(full_text, docs)
        yield "", sources, run_id, confidence, suggestions, html_answer, chunk_ids_used

    async def answer_stream_async(self, question: str, history_text: str = ""):
        docs, confidence = self._retrieve_docs(question)
        sources = list(dict.fromkeys(str(doc.metadata.get("filename", "unknown")) for doc in docs))
        chunk_ids_used = [
            str(doc.metadata.get("chunk_id", ""))
            for doc in docs
            if doc.metadata.get("chunk_id")
        ]
        context = self._build_labeled_context(docs)
        prompt = build_user_prompt(
            question=question,
            history_text=history_text,
            context=context,
            prompt_config=self._prompt_config,
        )

        run_tree = get_current_run_tree()
        run_id = str(run_tree.id) if run_tree else ""

        full_text = ""
        try:
            async for item in self._agent.astream(
                {"messages": [HumanMessage(content=prompt)]},
                stream_mode="messages",
            ):
                chunk_text = self._stream_item_text(item)
                if chunk_text is None:
                    continue
                full_text += chunk_text
                yield chunk_text, sources, run_id, confidence, [], None, chunk_ids_used
        except Exception as error:
            logger.warning("Async streaming failed, falling back to sync: %s", error)
            for val in self.answer_stream(question, history_text=history_text):
                yield val
            return

        suggestions = (
            self._generate_followup_suggestions(question, full_text, context)
            if getattr(self.settings, "stream_generate_suggestions", False) and full_text.strip()
            else []
        )
        html_answer, _ = self._annotate_citations(full_text, docs)
        yield "", sources, run_id, confidence, suggestions, html_answer, chunk_ids_used

    def submit_feedback(self, run_id: str, score: float, comment: str = "") -> bool:
        if not self.ls_client or not run_id:
            return False
        try:
            self.ls_client.create_feedback(
                run_id,
                key="user_score",
                score=score,
                comment=comment,
            )
            return True
        except Exception as exc:
            logger.warning("Failed to submit feedback to LangSmith: %s", exc)
            return False

    @traceable(run_type="retriever", name="retrieve_docs")
    def _retrieve_docs(self, question: str) -> tuple[list[Any], str]:
        if getattr(self.settings, "greeting_fast_path_enabled", False) and is_trivial_greeting(question):
            return [], ""
        chain = getattr(self, "_retrieval_chain", None)
        if chain is None:
            # Support tests that construct via RAGAgent.__new__(RAGAgent) and inject fakes.
            chain = self._build_retrieval_chain()
        return chain.retrieve(question).as_tuple()

    def status(self) -> dict[str, str]:
        ok, missing = self.settings.validate_required()
        return {
            "agent_mode": "rag",
            "ready": "yes" if ok else "no",
            "missing": ", ".join(missing) if missing else "none",
            "model": self.settings.chat_model,
            "fallback_model": self.settings.chat_model_fallback or "none",
            "quota_retry_seconds": str(self.settings.chat_quota_retry_seconds),
            "max_output_tokens": str(self.settings.max_output_tokens),
            "embedding": self.settings.embedding_model,
            "pinecone_index": self.settings.pinecone_index_name,
            "local_retrieval": "enabled" if self.settings.local_retrieval_enabled else "disabled",
            "internet_fallback": "enabled" if self.settings.internet_fallback_enabled else "disabled",
            "web_search_provider": self.settings.web_search_provider,
            **{f"langsmith_{k}": v for k, v in langsmith_status(self.settings).items()},
        }


# Backward-compatible private helper aliases
_extract_text = extract_text
_message_text = message_text
