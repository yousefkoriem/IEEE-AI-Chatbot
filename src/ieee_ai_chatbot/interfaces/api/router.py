"""FastAPI router and standalone application factory."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ...agents.factory import AgentFactory
from ...core.config import Settings
from ...services.rate_limiter import RateLimiter
from ...storage.chat_history import ChatHistoryRepository
from .schemas import ChatRequest, ChatResponse, HistoryResponse, SessionChatRequest

if TYPE_CHECKING:
    from ...container import AppContainer

logger = logging.getLogger(__name__)


def build_router(
    *,
    container: AppContainer | None = None,
    settings: Settings | None = None,
    agent: Any = None,
    chat_history_mgr: ChatHistoryRepository | None = None,
    rate_limiter: RateLimiter | None = None,
) -> APIRouter:
    """Build a reusable FastAPI ``APIRouter`` with all chatbot REST endpoints.

    Passing ``container`` shares the exact agent/history/rate-limiter singletons
    with the Gradio UI. Individual keyword arguments override container defaults
    for clean unit/integration test injection.
    """
    cfg = settings or (container.settings if container else Settings.from_env())
    history_mgr = chat_history_mgr or (
        container.chat_history if container else ChatHistoryRepository(cfg.chat_history_db_path)
    )
    chat_agent = agent or (
        container.agent
        if container
        else AgentFactory.create(cfg, get_chunk_boosts=history_mgr.get_chunk_boosts)
    )
    limiter = rate_limiter or (
        container.rate_limiter
        if container
        else RateLimiter(
            max_requests=cfg.rate_limit_max_requests,
            window_seconds=cfg.rate_limit_window_seconds,
        )
    )

    router = APIRouter(tags=["IEEE AI Chatbot"])

    def _rate_check(request: Request) -> None:
        forwarded = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
        client_ip = forwarded or (request.client.host if request.client else "unknown")
        allowed, _ = limiter.check(client_ip)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait before sending another request.",
            )

    def _history_to_text(messages: list[dict]) -> str:
        return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)

    @router.get("/health", summary="Liveness probe")
    async def health() -> dict:
        return {"status": "ok"}

    @router.get("/status", summary="Agent + KB status")
    async def status() -> dict:
        return {"status": chat_agent.status()}

    @router.post("/chat", response_model=ChatResponse, summary="Stateless Q&A — you manage the history")
    async def chat_stateless(body: ChatRequest, request: Request) -> ChatResponse:
        _rate_check(request)
        history_text = _history_to_text(body.history)
        try:
            answer, sources, run_id, confidence, suggestions, _ = chat_agent.answer(
                body.message,
                history_text=history_text,
                generate_suggestions=body.generate_suggestions,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Error in /chat: %s", exc)
            raise HTTPException(status_code=500, detail="Internal error") from exc

        return ChatResponse(
            answer=answer,
            sources=sources,
            confidence=confidence,
            suggestions=suggestions if isinstance(suggestions, list) else [],
            run_id=run_id,
        )

    @router.post(
        "/chat/session",
        response_model=ChatResponse,
        summary="Stateful Q&A — server stores memory per session_key",
    )
    async def chat_with_session(body: SessionChatRequest, request: Request) -> ChatResponse:
        _rate_check(request)
        conv_id = history_mgr.get_or_create_conversation(body.session_key)
        history_items = history_mgr.get_history(conv_id)
        history_text = _history_to_text(history_items)

        history_mgr.auto_title(conv_id, body.message)
        history_mgr.add_message(conv_id, "user", body.message)

        try:
            answer, sources, run_id, confidence, suggestions, _ = chat_agent.answer(
                body.message,
                history_text=history_text,
                generate_suggestions=body.generate_suggestions,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Error in /chat/session: %s", exc)
            raise HTTPException(status_code=500, detail="Internal error") from exc

        history_mgr.add_message(conv_id, "assistant", answer)

        return ChatResponse(
            answer=answer,
            sources=sources,
            confidence=confidence,
            suggestions=suggestions if isinstance(suggestions, list) else [],
            run_id=run_id,
        )

    @router.get(
        "/chat/history/{session_key}",
        response_model=HistoryResponse,
        summary="Fetch conversation history for a session",
    )
    async def get_history(session_key: str, request: Request) -> HistoryResponse:
        _rate_check(request)
        conv_id = history_mgr.get_or_create_conversation(session_key)
        return HistoryResponse(session_key=session_key, messages=history_mgr.get_history(conv_id))

    @router.delete(
        "/chat/history/{session_key}",
        summary="Clear all history for a session",
    )
    async def delete_history(session_key: str, request: Request) -> dict:
        _rate_check(request)
        convs = history_mgr.list_conversations(session_key)
        for conv in convs:
            history_mgr.delete_conversation(conv["id"])
        return {"deleted": len(convs), "session_key": session_key}

    return router


def build_api(**router_kwargs: Any) -> FastAPI:
    """Wrap ``build_router()`` in a standalone FastAPI application with CORS."""
    cors_raw = os.getenv("API_CORS_ORIGINS", "*")
    allow_all = cors_raw.strip() == "*"
    cors_origins = ["*"] if allow_all else [o.strip() for o in cors_raw.split(",")]

    app = FastAPI(
        title="IEEE AI Chatbot — REST API",
        description=(
            "Standalone REST API for the IEEE Beni Suef RAG Chatbot.\n\n"
            "When running embedded in Gradio (HF Spaces), endpoints are available "
            "under `/api/v1/` on the same port as the UI."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=not allow_all,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(build_router(**router_kwargs))

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception: %s", exc)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    return app
