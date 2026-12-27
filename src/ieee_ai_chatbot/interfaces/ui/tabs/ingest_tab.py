"""Ingest tab builder."""

from __future__ import annotations

import gradio as gr

from ..handlers import UIHandlers


def build_ingest_tab(handlers: UIHandlers) -> None:
    settings = handlers.settings
    with gr.Tab("📥 Ingest"):
        with gr.Row():
            with gr.Column(scale=1):
                with gr.Group(elem_classes=["ingest-group"]):
                    gr.Markdown('<span class="ingest-group-title">📄 Upload Files</span>')
                    uploader = gr.Files(
                        label="PDF, PPT, DOC, MD, HTML",
                        file_count="multiple",
                        file_types=[".pdf", ".ppt", ".pptx", ".docx", ".doc", ".md", ".html"],
                    )
                    upload_button = gr.Button("Upload + Index", variant="primary")
                    upload_output = gr.HTML(value="", elem_classes=["output-box"])
                    upload_button.click(fn=handlers.upload_fn, inputs=[uploader], outputs=[upload_output])

                with gr.Group(elem_classes=["ingest-group"]):
                    gr.Markdown('<span class="ingest-group-title">📁 Local Sync</span>')
                    sync_button = gr.Button("Sync Local Docs", elem_classes=["secondary-btn"])
                    sync_output = gr.HTML(value="", elem_classes=["output-box"])
                    sync_button.click(fn=handlers.sync_fn, inputs=None, outputs=[sync_output])

            with gr.Column(scale=1):
                with gr.Group(elem_classes=["ingest-group"]):
                    gr.Markdown('<span class="ingest-group-title">📝 Raw Text</span>')
                    text_input = gr.Textbox(label="Text Content", lines=3, placeholder="Paste text to index...")
                    text_source = gr.Textbox(label="Source Name", placeholder="e.g., notes_2026.txt")
                    text_button = gr.Button("Ingest Text", elem_classes=["secondary-btn"])
                    text_output = gr.HTML(value="", elem_classes=["output-box"])
                    text_button.click(
                        fn=handlers.text_ingest_fn,
                        inputs=[text_input, text_source],
                        outputs=[text_output],
                    )

                with gr.Group(elem_classes=["ingest-group"]):
                    gr.Markdown('<span class="ingest-group-title">🌐 Website Crawl</span>')
                    website_url = gr.Textbox(label="URL", value=settings.website_default_url)
                    website_max_pages = gr.Number(label="Max pages", value=settings.website_max_pages, precision=0)
                    website_button = gr.Button("Crawl + Index", elem_classes=["secondary-btn"])
                    website_output = gr.HTML(value="", elem_classes=["output-box"])
                    website_button.click(
                        fn=handlers.website_fn,
                        inputs=[website_url, website_max_pages],
                        outputs=[website_output],
                    )

                with gr.Group(elem_classes=["ingest-group"]):
                    gr.Markdown('<span class="ingest-group-title">🔗 Batch URLs</span>')
                    batch_urls_input = gr.Textbox(
                        label="One URL per line",
                        lines=3,
                        placeholder="https://example.com/page1\nhttps://example.com/page2",
                    )
                    batch_url_button = gr.Button("Crawl & Index All", elem_classes=["secondary-btn"])
                    batch_url_output = gr.HTML(value="", elem_classes=["output-box"])
                    batch_url_button.click(
                        fn=handlers.batch_url_fn,
                        inputs=[batch_urls_input],
                        outputs=[batch_url_output],
                    )

        with gr.Accordion("📂 Source Manager", open=False):
            ingest_sources_display = gr.Markdown("Click refresh to list sources.", elem_classes=["prose-custom"])
            with gr.Row():
                refresh_ingest_sources_btn = gr.Button("🔄 List Sources", variant="primary", size="sm")
            refresh_ingest_sources_btn.click(
                fn=lambda: handlers.list_sources_table(max_len=55, code_wrap=True),
                inputs=None,
                outputs=[ingest_sources_display],
            )

        with gr.Accordion("📋 Ingestion Log", open=False):
            log_display = gr.HTML("<div class='prose-custom'>No ingestion activity yet.</div>")
            with gr.Row():
                refresh_log_btn = gr.Button("🔄 Refresh Log", size="sm")
                refresh_log_btn.click(fn=handlers.refresh_log_html, inputs=None, outputs=[log_display])
            clear_log_btn = gr.Button("🗑️ Clear Log", size="sm")
            clear_log_btn.click(fn=handlers.clear_log_html, inputs=None, outputs=[log_display])
