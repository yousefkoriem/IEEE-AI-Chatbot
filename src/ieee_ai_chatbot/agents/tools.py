"""Dependency-injected tool factory for tool-calling LangGraph agents."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_core.tools import tool

from ..core.interfaces import BaseRetriever
from ..core.text import message_text

_ALLOWED_SCRAPE_DOMAINS = ("ieee.org", "ieee.org.eg", "bsu.edu.eg")


def format_tool_context(docs: list[Document], max_chars: int = 4000) -> str:
    """Format retrieved documents cleanly for tool responses."""
    if not docs:
        return "No relevant documents found in the knowledge base."

    parts: list[str] = []
    total = 0
    for idx, doc in enumerate(docs, 1):
        remaining = max_chars - total
        if remaining <= 0:
            break
        text = doc.page_content.strip()
        source = doc.metadata.get("filename") or doc.metadata.get("source") or "unknown"
        snippet = text[: min(len(text), remaining, 1200)]
        if len(text) > len(snippet):
            snippet += "..."
        parts.append(f"[{idx}] (source: {source})\n{snippet}")
        total += len(snippet)
    return "\n\n".join(parts)


class AgentToolFactory:
    """Creates closure-bound LangChain tools without module-level global state."""

    def __init__(
        self,
        retriever: BaseRetriever,
        fallback_llm: Any,
        *,
        vtools_ou_code: str = "",
        web_search_fn: Any = None,
    ) -> None:
        self._retriever = retriever
        self._fallback_llm = fallback_llm
        self._vtools_ou_code = vtools_ou_code
        self._web_search_fn = web_search_fn

    def build_tools(self) -> list[Any]:
        retriever = self._retriever
        fallback_llm = self._fallback_llm
        vtools_ou_code = self._vtools_ou_code
        web_search_fn = self._web_search_fn

        @tool
        def retrieve_knowledge_base(query: str) -> str:
            """Search the IEEE Beni-Suef University Student Branch knowledge base."""
            try:
                result = retriever.retrieve(query)
                return format_tool_context(result.docs)
            except Exception as exc:
                return f"Error retrieving knowledge base: {exc}"

        @tool
        def web_search(query: str) -> str:
            """Search the web for general IEEE information not in the local knowledge base."""
            try:
                if web_search_fn is not None:
                    docs = web_search_fn(query)
                    return format_tool_context(docs)
                from langchain_community.tools import DuckDuckGoSearchRun

                return DuckDuckGoSearchRun().run(query)
            except Exception:
                return "Search unavailable"

        @tool
        def scrape_ieee_page(url: str) -> str:
            """Fetch text from a trusted IEEE or university page (ieee.org, ieee.org.eg, bsu.edu.eg)."""
            try:
                domain = urlparse(url).netloc
                if not any(domain == d or domain.endswith("." + d) for d in _ALLOWED_SCRAPE_DOMAINS):
                    return f"Error: Domain {domain} is not whitelisted."
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                soup = BeautifulSoup(response.text, "html.parser")
                return soup.get_text(separator="\n", strip=True)[:3000]
            except Exception as exc:
                return f"Error scraping page: {exc}"

        @tool
        def get_ieee_events(time_range: str = "upcoming") -> str:
            """Fetch IEEE Beni-Suef Student Branch events from the IEEE vTools API."""
            try:
                params: dict[str, str] = {"time_range": time_range}
                if vtools_ou_code:
                    params["ou_code"] = vtools_ou_code
                response = requests.get("https://events.vtools.ieee.org/api/v8/events", params=params, timeout=10)
                response.raise_for_status()
                events = response.json()
                lines = [f"Found {len(events)} events."]
                for idx, event in enumerate(events[:5], 1):
                    lines.append(f"{idx}. {event.get('title', 'Unknown')} - {event.get('start_time', 'Unknown')}")
                return "\n".join(lines)
            except Exception as exc:
                return f"Error fetching events: {exc}"

        @tool
        def suggest_followups(conversation_summary: str) -> str:
            """Generate 3 short follow-up question suggestions for the conversation."""
            if fallback_llm is None:
                return "Fallback model not initialized"
            try:
                prompt = (
                    "Based on this conversation summary, generate 3 follow-up questions.\n"
                    f"Summary: {conversation_summary}"
                )
                return message_text(fallback_llm.invoke(prompt))
            except Exception as exc:
                return f"Error suggesting followups: {exc}"

        return [
            retrieve_knowledge_base,
            web_search,
            scrape_ieee_page,
            get_ieee_events,
            suggest_followups,
        ]
