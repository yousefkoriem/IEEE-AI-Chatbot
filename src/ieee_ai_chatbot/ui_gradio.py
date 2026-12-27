"""Compatibility shim — implementation moved to ``ieee_ai_chatbot.interfaces.ui``."""

from .interfaces.ui import (
    CSS,
    THEME,
    create_demo,
    get_admin_info as _get_admin_info,
    history_to_text as _history_to_text,
    normalize_history as _normalize_history,
    render_share as _render_share,
    strip_ui_artifacts as _strip_ui_artifacts,
)

__all__ = [
    "CSS",
    "THEME",
    "_get_admin_info",
    "_history_to_text",
    "_normalize_history",
    "_render_share",
    "_strip_ui_artifacts",
    "create_demo",
]
