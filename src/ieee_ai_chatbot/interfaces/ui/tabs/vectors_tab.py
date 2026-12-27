"""Vectors inspection tab builder."""

from __future__ import annotations

import gradio as gr

from ..handlers import UIHandlers


def build_vectors_tab(handlers: UIHandlers, toast_container: gr.HTML) -> None:
    with gr.Tab("🔍 Vectors"):
        with gr.Column(elem_classes=["glass-card"]):
            gr.Markdown("### 🔎 Search Vectors", elem_classes=["prose-custom"])
            with gr.Row():
                search_query = gr.Textbox(
                    label="Query",
                    placeholder="Search across all indexed chunks...",
                    scale=4,
                )
                search_top_k = gr.Slider(minimum=1, maximum=20, value=5, step=1, label="Results", scale=1)
                search_btn = gr.Button("Search", variant="primary", scale=1)
            search_results = gr.Markdown("Enter a query and click Search.", elem_classes=["prose-custom"])
            preview_content = gr.Markdown("", elem_classes=["prose-custom"], visible=False)
            search_state = gr.State([])

            search_btn.click(
                fn=handlers.vector_search_fn,
                inputs=[search_query, search_top_k],
                outputs=[search_results, search_state, preview_content],
            )

            with gr.Row():
                view_idx = gr.Textbox(label="View result #", placeholder="e.g., 1", scale=1)
                view_btn = gr.Button("View Full", variant="primary", scale=0)
            view_btn.click(
                fn=handlers.view_full_chunk,
                inputs=[view_idx, search_state],
                outputs=[preview_content],
            )

            gr.HTML("<hr style='border-color: rgba(255,255,255,0.1); margin: 20px 0;'>")

            gr.Markdown("### 🔎 View Source Chunks", elem_classes=["prose-custom"])
            with gr.Row():
                view_source_id = gr.Textbox(
                    label="Source ID",
                    placeholder="Paste source ID to see its chunks",
                    scale=4,
                )
                view_source_btn = gr.Button("View Chunks", variant="primary", scale=1)
            source_chunks_display = gr.Markdown("", elem_classes=["prose-custom"])
            view_source_btn.click(
                fn=handlers.view_source_chunks_fn,
                inputs=[view_source_id],
                outputs=[source_chunks_display],
            )

            gr.HTML("<hr style='border-color: rgba(255,255,255,0.1); margin: 20px 0;'>")

            gr.Markdown("### 📂 Source Manager", elem_classes=["prose-custom"])
            sources_display = gr.Markdown("Click refresh to list sources.", elem_classes=["prose-custom"])
            with gr.Row():
                refresh_sources_btn = gr.Button("🔄 List Sources", variant="primary")
                refresh_sources_btn.click(
                    fn=lambda: handlers.list_sources_table(max_len=60, code_wrap=False),
                    inputs=None,
                    outputs=[sources_display],
                )

            gr.Markdown("### 🗑️ Delete Source", elem_classes=["prose-custom"])
            with gr.Row():
                delete_source_input = gr.Textbox(
                    label="Source ID to delete",
                    placeholder="Paste the full source ID from the list above",
                    scale=4,
                )
                delete_source_btn = gr.Button("Delete", variant="stop", scale=1)
            delete_source_btn.click(
                fn=handlers.delete_source_fn,
                inputs=[delete_source_input],
                outputs=[toast_container],
            )
