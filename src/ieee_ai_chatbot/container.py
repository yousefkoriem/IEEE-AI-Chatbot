"""Composition Root wiring shared services, repositories, and the active chat agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .agents.factory import AgentFactory
from .core.config import Settings
from .core.interfaces import BaseChatAgent
from .rag.ingestion import IngestionService
from .rag.stats import KnowledgeBaseStatsService
from .services.analytics import AnalyticsService
from .services.rate_limiter import RateLimiter
from .storage.chat_history import ChatHistoryRepository
from .storage.sharing import ShareRepository


@dataclass(slots=True)
class AppContainer:
    """Holds application singletons shared across UI and REST API entrypoints."""

    settings: Settings
    chat_history: ChatHistoryRepository
    shares: ShareRepository
    rate_limiter: RateLimiter
    agent: BaseChatAgent
    stats_service: KnowledgeBaseStatsService
    ingestion_service: IngestionService
    analytics_service: AnalyticsService

    @classmethod
    def from_env(
        cls,
        settings: Settings | None = None,
        *,
        agent: BaseChatAgent | None = None,
        chat_history: ChatHistoryRepository | None = None,
        shares: ShareRepository | None = None,
        rate_limiter: RateLimiter | None = None,
        vectorstore: Any = None,
    ) -> "AppContainer":
        cfg = settings or Settings.from_env()
        history_repo = chat_history or ChatHistoryRepository(cfg.chat_history_db_path)
        share_repo = shares or ShareRepository(cfg.chat_history_db_path)
        limiter = rate_limiter or RateLimiter(
            max_requests=cfg.rate_limit_max_requests,
            window_seconds=cfg.rate_limit_window_seconds,
        )
        chat_agent = agent or AgentFactory.create(
            cfg,
            get_chunk_boosts=history_repo.get_chunk_boosts,
            vectorstore=vectorstore,
        )
        return cls(
            settings=cfg,
            chat_history=history_repo,
            shares=share_repo,
            rate_limiter=limiter,
            agent=chat_agent,
            stats_service=KnowledgeBaseStatsService(cfg),
            ingestion_service=IngestionService(cfg),
            analytics_service=AnalyticsService(cfg),
        )
