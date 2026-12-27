"""Admin tab builder."""

from __future__ import annotations

import gradio as gr

from ..handlers import UIHandlers


def build_admin_tab(handlers: UIHandlers) -> None:
    with gr.Tab("🛠️ Admin"):
        with gr.Column(elem_classes=["glass-card"]):
            admin_info = gr.Markdown(handlers.admin_info(), elem_classes=["prose-custom"])
            admin_refresh = gr.Button("🔄 Refresh System Info", variant="primary")
            admin_refresh.click(fn=handlers.admin_info, inputs=None, outputs=[admin_info])
