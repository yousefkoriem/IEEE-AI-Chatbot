"""Compatibility shim — implementation moved to ``ieee_ai_chatbot.services.analytics``."""

from .services.analytics import (
    AnalyticsService,
    export_runs_csv,
    get_feedback_summary,
    get_feedback_timeseries,
    get_latency_stats,
    get_latency_timeseries,
    get_recent_runs,
    get_top_queries,
)

__all__ = [
    "AnalyticsService",
    "export_runs_csv",
    "get_feedback_summary",
    "get_feedback_timeseries",
    "get_latency_stats",
    "get_latency_timeseries",
    "get_recent_runs",
    "get_top_queries",
]
