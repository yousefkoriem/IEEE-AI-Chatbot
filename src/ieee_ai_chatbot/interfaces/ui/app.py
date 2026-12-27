"""Gradio Blocks composition root assembling all tabs and hidden API endpoints."""

from __future__ import annotations

import atexit

import gradio as gr

from ...container import AppContainer
from ...rag.watcher import DocWatcher
from .handlers import UIHandlers
from .styles import CSS, THEME
from .tabs.admin_tab import build_admin_tab
from .tabs.analytics_tab import build_analytics_tab
from .tabs.chat_tab import build_chat_tab
from .tabs.ingest_tab import build_ingest_tab
from .tabs.vectors_tab import build_vectors_tab

_HEADER_HTML = """
<div class="glass-card header-bar">
    <div class="header-logo">I</div>
    <div class="header-info">
        <div class="header-title">IEEE AI Chatbot</div>
        <div class="header-subtitle">IEEE Beni Suef Student Branch</div>
    </div>
    <div class="header-badge">⚡ AI Powered</div>
</div>
<script>
document.addEventListener('keydown', function(e) {
    if (e.ctrlKey && e.key === 'Enter') {
        var sendBtn = document.querySelector('.send-btn');
        if (sendBtn) sendBtn.click();
    }
    if (e.key === 'Escape') {
        var input = document.querySelector('.input-textbox textarea');
        if (input && document.activeElement === input) input.blur();
    }
});
</script>
"""


def create_demo(container: AppContainer | None = None) -> gr.Blocks:
    """Create the Gradio Blocks UI wired to a shared ``AppContainer``."""
    app_container = container or AppContainer.from_env()
    handlers = UIHandlers(app_container)

    watcher = DocWatcher(
        app_container.settings,
        callback=lambda msg: handlers.log_ingestion("AutoSync", msg, "info"),
        ingestion_service=app_container.ingestion_service,
    )
    watcher.start()
    atexit.register(watcher.stop)

    with gr.Blocks(title="IEEE AI Chatbot", css=CSS, theme=THEME) as demo:
        state = {
            "conv_id_state": gr.State(0),
            "session_key_state": gr.State("default"),
            "current_run_id": gr.State(""),
            "current_sources": gr.State([]),
            "current_confidence": gr.State(""),
            "current_suggestions": gr.State([]),
            "current_chunk_ids": gr.State([]),
            "current_share_id": gr.State(""),
        }

        toast_container = gr.HTML("<div id='toast-container'></div>")
        gr.HTML(_HEADER_HTML)

        with gr.Tabs(elem_classes=["top-tabs"]):
            build_chat_tab(demo, handlers, state)
            build_ingest_tab(handlers)
            build_vectors_tab(handlers, toast_container)
            build_analytics_tab(handlers)
            build_admin_tab(handlers)

        # Hidden Gradio API endpoints
        api_message = gr.Textbox(visible=False)
        api_output = gr.Textbox(visible=False)
        api_trigger = gr.Button(visible=False)
        api_trigger.click(
            fn=handlers.chat_api_fn,
            inputs=[api_message],
            outputs=[api_output],
            api_name="chat_once",
            queue=False,
        )

        api_turn_message = gr.Textbox(visible=False)
        api_turn_history = gr.Textbox(visible=False)
        api_turn_reply = gr.Textbox(visible=False)
        api_turn_history_out = gr.Textbox(visible=False)
        api_turn_trigger = gr.Button(visible=False)
        api_turn_trigger.click(
            fn=handlers.chat_turn_api_fn,
            inputs=[api_turn_message, api_turn_history],
            outputs=[api_turn_reply, api_turn_history_out],
            api_name="chat_turn",
            queue=False,
        )

        share_id_input = gr.Textbox(visible=False)
        share_viewer_output = gr.Markdown(visible=False, elem_classes=["prose-custom"])
        share_viewer_trigger = gr.Button(visible=False)
        share_viewer_trigger.click(
            fn=handlers.render_share,
            inputs=[share_id_input],
            outputs=[share_viewer_output],
            api_name="view_share",
            queue=False,
        )

    return demo
