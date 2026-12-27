"""HF Spaces entrypoint: Gradio UI + embedded FastAPI REST router on port 7860."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

import gradio as gr
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ieee_ai_chatbot.container import AppContainer
from ieee_ai_chatbot.interfaces.api import build_router
from ieee_ai_chatbot.interfaces.ui import CSS, THEME, create_demo


# Silence Python 3.11 asyncio shutdown noise (harmless ValueError from Gradio)
if sys.version_info < (3, 12):
    _orig_close = asyncio.selector_events.BaseSelectorEventLoop.close

    def _patched_close(self):
        try:
            _orig_close(self)
        except ValueError:
            pass

    asyncio.selector_events.BaseSelectorEventLoop.close = _patched_close


def create_app(container: AppContainer | None = None) -> FastAPI:
    """Create the combined FastAPI + Gradio application sharing one container."""
    app_container = container or AppContainer.from_env()

    cors_raw = os.getenv("API_CORS_ORIGINS", "*")
    allow_all = cors_raw.strip() == "*"
    cors_origins = ["*"] if allow_all else [o.strip() for o in cors_raw.split(",") if o.strip()]

    fastapi_app = FastAPI(
        title="IEEE AI Chatbot",
        version="1.0.0",
        docs_url="/api/v1/docs",
        redoc_url="/api/v1/redoc",
        openapi_url="/api/v1/openapi.json",
    )
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=not allow_all,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register REST API routes BEFORE mounting Gradio so /api/v1/* always wins.
    fastapi_app.include_router(build_router(container=app_container), prefix="/api/v1")

    demo = create_demo(container=app_container)
    return gr.mount_gradio_app(
        fastapi_app,
        demo,
        path="/",
        ssr_mode=False,
        theme=THEME,
        css=CSS,
    )


def main() -> None:
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run(create_app(), host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
