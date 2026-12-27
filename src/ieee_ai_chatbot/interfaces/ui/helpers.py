"""UI presentation helpers: toasts, session keys, sharing, and admin summary."""

from __future__ import annotations

import platform
from typing import Any

import gradio as gr

from ...core.config import Settings
from ...storage.sharing import ShareRepository


def toast_html(message: str, toast_type: str = "info") -> str:
    icons = {"success": "✅", "error": "❌", "info": "ℹ️", "warning": "⚠️"}
    icon = icons.get(toast_type, "ℹ️")
    return f'<div id="toast-container"><div class="toast toast-{toast_type}">{icon} {message}</div></div>'


def extract_session_key(request: gr.Request | None) -> str:
    if request is None:
        return "default"
    session_hash = getattr(request, "session_hash", None)
    if isinstance(session_hash, str) and session_hash.strip():
        return f"session:{session_hash.strip()}"
    header_session_id = (
        request.headers.get("x-session-id")
        or request.headers.get("x-client-id")
        or ""
    ).strip()
    if header_session_id:
        return f"header:{header_session_id}"
    forwarded_for = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    if forwarded_for:
        return f"ip:{forwarded_for}"
    if request.client and request.client.host:
        return f"ip:{request.client.host}"
    return "default"


def render_share(share_id: str, share_repo: ShareRepository | None = None) -> str:
    try:
        mgr = share_repo or ShareRepository(Settings.from_env().chat_history_db_path)
        data = mgr.get_share(share_id.strip())
        if not data:
            return "⚠️ Share not found. The link may be expired or invalid."
        return (
            f"### ❓ {data['question']}\n\n"
            f"{data['answer']}\n\n"
            f"---\n"
            f"*Shared from IEEE AI Chatbot*"
        )
    except Exception as exc:
        return f"Error: {exc}"


def get_admin_info(agent: Any, settings: Settings) -> str:
    status = agent.status() if hasattr(agent, "status") else {}
    lines = [
        "## 🛠️ System Information",
        "",
        f"**Python:** {platform.python_version()}",
        f"**Agent Mode:** {getattr(settings, 'agent_mode', 'rag')}",
        f"**Chat Model:** {settings.chat_model}",
        f"**Fallback Model:** {settings.chat_model_fallback}",
        f"**Embedding Model:** {settings.embedding_model}",
        f"**Vector Store:** {settings.vector_store_type}",
        f"**Pinecone Index:** {settings.pinecone_index_name}",
        f"**Web Search Provider:** {settings.web_search_provider}",
        f"**LangSmith Tracing:** {'enabled' if settings.langsmith_tracing else 'disabled'}",
        f"**Rate Limit:** {settings.rate_limit_max_requests} req/{settings.rate_limit_window_seconds}s",
        f"**Feedback Boost:** {'enabled' if settings.feedback_boost_enabled else 'disabled'} (factor: {settings.feedback_boost_factor})",
        f"**Retriever K:** {settings.retriever_k}",
        f"**Max Output Tokens:** {settings.max_output_tokens}",
        f"**Temperature:** {settings.temperature}",
        f"**Chunk Size:** {settings.chunk_size} / Overlap: {settings.chunk_overlap}",
        f"**Max Pages (crawl):** {settings.website_max_pages}",
        "",
        "### Agent Status",
    ]
    for key, val in status.items():
        lines.append(f"- **{key}:** {val}")
    return "\n".join(lines)
