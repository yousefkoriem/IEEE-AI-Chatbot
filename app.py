"""HF Spaces entrypoint: Gradio UI + embedded FastAPI REST router on port 7860."""

import asyncio
import logging
import sys
import threading
from pathlib import Path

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


def main() -> None:
    container = AppContainer.from_env()
    demo = create_demo(container=container)

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        prevent_thread_lock=True,
        theme=THEME,
        css=CSS,
    )

    # Mount the REST API router onto Gradio's underlying FastAPI app, reusing
    # the same agent, history repository, and rate limiter as the UI.
    router = build_router(container=container)
    demo.app.include_router(router, prefix="/api/v1")

    threading.Event().wait()


if __name__ == "__main__":
    main()
