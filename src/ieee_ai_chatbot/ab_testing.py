"""Compatibility shim — implementation moved to ``ieee_ai_chatbot.services.ab_testing``."""

from .services.ab_testing import (
    CONFIG_ERROR,
    Case,
    ConfigError,
    Variant,
    evaluate_answer,
    load_cases,
    load_config,
    rank_variants,
    render_markdown_report,
    run_variants,
    summarize_runs,
)

__all__ = [
    "CONFIG_ERROR",
    "Case",
    "ConfigError",
    "Variant",
    "evaluate_answer",
    "load_cases",
    "load_config",
    "rank_variants",
    "render_markdown_report",
    "run_variants",
    "summarize_runs",
]
