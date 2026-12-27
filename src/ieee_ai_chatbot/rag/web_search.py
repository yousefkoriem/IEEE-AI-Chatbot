"""Web search fallback providers (Strategy + Registry patterns)."""

from __future__ import annotations

import logging
from urllib.parse import parse_qs, unquote, urlparse

import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document

from ..core.config import Settings
from ..core.interfaces import BaseSearchProvider

logger = logging.getLogger(__name__)


def _resolve_duckduckgo_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.netloc != "duckduckgo.com":
        return url
    uddg = parse_qs(parsed.query).get("uddg", [])
    return unquote(uddg[0]) if uddg else url


class DuckDuckGoSearchProvider(BaseSearchProvider):
    name = "duckduckgo"

    def search(
        self,
        question: str,
        max_results: int,
        timeout_seconds: int,
    ) -> list[Document]:
        response = requests.get(
            "https://duckduckgo.com/html/",
            params={"q": question},
            timeout=timeout_seconds,
            headers={"User-Agent": "IEEE-AI-Chatbot-RAG/1.0"},
        )
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")
        documents: list[Document] = []
        for result in soup.select("div.result"):
            title_anchor = result.select_one("a.result__a")
            if not title_anchor:
                continue
            snippet_node = result.select_one(".result__snippet")
            title = title_anchor.get_text(" ", strip=True)
            resolved_url = _resolve_duckduckgo_url(title_anchor.get("href", ""))
            snippet = snippet_node.get_text(" ", strip=True) if snippet_node else ""
            documents.append(
                Document(
                    page_content=f"Title: {title}\nSnippet: {snippet}".strip(),
                    metadata={
                        "source": resolved_url,
                        "url": resolved_url,
                        "filename": resolved_url,
                        "origin": "web-search",
                        "title": title,
                    },
                )
            )
            if len(documents) >= max_results:
                break
        return documents


class TavilySearchProvider(BaseSearchProvider):
    name = "tavily"

    def __init__(self, api_key: str = "", fallback: BaseSearchProvider | None = None) -> None:
        self._api_key = api_key
        self._fallback = fallback or DuckDuckGoSearchProvider()

    def search(
        self,
        question: str,
        max_results: int,
        timeout_seconds: int,
    ) -> list[Document]:
        if not self._api_key:
            logger.warning("Tavily API key not set, falling back to DuckDuckGo")
            return self._fallback.search(question, max_results, timeout_seconds)
        try:
            resp = requests.post(
                "https://api.tavily.com/search",
                json={"api_key": self._api_key, "query": question, "max_results": max_results},
                timeout=timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            return [
                Document(
                    page_content=f"Title: {r.get('title', '')}\nSnippet: {r.get('content', '')}",
                    metadata={
                        "source": r.get("url", ""),
                        "url": r.get("url", ""),
                        "filename": r.get("url", ""),
                        "origin": "web-search",
                        "title": r.get("title", ""),
                    },
                )
                for r in data.get("results", [])
            ]
        except Exception as exc:
            logger.warning("Tavily search failed: %s, falling back to DuckDuckGo", exc)
            return self._fallback.search(question, max_results, timeout_seconds)


class SerpApiSearchProvider(BaseSearchProvider):
    name = "serpapi"

    def __init__(self, api_key: str = "", fallback: BaseSearchProvider | None = None) -> None:
        self._api_key = api_key
        self._fallback = fallback or DuckDuckGoSearchProvider()

    def search(
        self,
        question: str,
        max_results: int,
        timeout_seconds: int,
    ) -> list[Document]:
        if not self._api_key:
            logger.warning("SerpAPI key not set, falling back to DuckDuckGo")
            return self._fallback.search(question, max_results, timeout_seconds)
        try:
            resp = requests.get(
                "https://serpapi.com/search",
                params={"api_key": self._api_key, "q": question, "num": max_results, "engine": "google"},
                timeout=timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            return [
                Document(
                    page_content=f"Title: {r.get('title', '')}\nSnippet: {r.get('snippet', '')}",
                    metadata={
                        "source": r.get("link", ""),
                        "url": r.get("link", ""),
                        "filename": r.get("link", ""),
                        "origin": "web-search",
                        "title": r.get("title", ""),
                    },
                )
                for r in data.get("organic_results", [])
            ]
        except Exception as exc:
            logger.warning("SerpAPI search failed: %s, falling back to DuckDuckGo", exc)
            return self._fallback.search(question, max_results, timeout_seconds)


class GoogleSearchProvider(BaseSearchProvider):
    name = "google"

    def __init__(self, fallback: BaseSearchProvider | None = None) -> None:
        self._fallback = fallback or DuckDuckGoSearchProvider()

    def search(
        self,
        question: str,
        max_results: int,
        timeout_seconds: int,
    ) -> list[Document]:
        response = requests.get(
            "https://www.google.com/search",
            params={"q": question, "num": max_results},
            timeout=timeout_seconds,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
                ),
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")
        documents: list[Document] = []
        for result in soup.select("div.g"):
            title_anchor = result.select_one("a")
            if not title_anchor:
                continue
            href = title_anchor.get("href", "")
            if not href.startswith("http"):
                continue
            title_el = title_anchor.select_one("h3")
            snippet_el = result.select_one("div[data-sncf], div.VwiC3b, span.aCOpRe")
            title = title_el.get_text(" ", strip=True) if title_el else ""
            snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
            documents.append(
                Document(
                    page_content=f"Title: {title}\nSnippet: {snippet}".strip(),
                    metadata={
                        "source": href,
                        "url": href,
                        "filename": href,
                        "origin": "web-search",
                        "title": title,
                    },
                )
            )
            if len(documents) >= max_results:
                break

        if not documents:
            logger.info("Google scraping returned no results, falling back to DuckDuckGo")
            return self._fallback.search(question, max_results, timeout_seconds)
        return documents


class SearchProviderRegistry:
    """Registry resolving provider names to ``BaseSearchProvider`` instances."""

    def __init__(self) -> None:
        self._providers: dict[str, BaseSearchProvider] = {}

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "SearchProviderRegistry":
        registry = cls()
        ddg = DuckDuckGoSearchProvider()
        tavily_key = (settings.web_search_tavily_key or "") if settings else ""
        serpapi_key = (settings.web_search_serpapi_key or "") if settings else ""
        registry.register(GoogleSearchProvider(fallback=ddg))
        registry.register(ddg)
        registry.register(TavilySearchProvider(api_key=tavily_key, fallback=ddg))
        registry.register(SerpApiSearchProvider(api_key=serpapi_key, fallback=ddg))
        return registry

    def register(self, provider: BaseSearchProvider) -> None:
        self._providers[provider.name.lower()] = provider

    def get(self, name: str) -> BaseSearchProvider:
        key = (name or "google").lower()
        provider = self._providers.get(key)
        if provider is None:
            logger.warning("Unknown search provider '%s', falling back to Google", name)
            return self._providers["google"]
        return provider


def search_web_snippets(
    question: str,
    max_results: int,
    timeout_seconds: int,
    settings: Settings | None = None,
) -> list[Document]:
    if not question.strip():
        return []
    registry = SearchProviderRegistry.from_settings(settings)
    provider_name = (settings.web_search_provider or "google") if settings else "google"
    return registry.get(provider_name).search(question, max_results, timeout_seconds)
