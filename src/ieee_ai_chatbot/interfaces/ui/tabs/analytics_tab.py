"""Analytics tab builder."""

from __future__ import annotations

import gradio as gr

from ..handlers import UIHandlers


def build_analytics_tab(handlers: UIHandlers) -> None:
    with gr.Tab("📈 Analytics"):
        with gr.Column(elem_classes=["glass-card"]):
            with gr.Row():
                analytics_range = gr.Radio(
                    ["24h", "7d", "30d"],
                    value="7d",
                    label="Time Range",
                    elem_classes=["pill-group"],
                )
            with gr.Row():
                analytics_fb = gr.Markdown("Loading feedback...", elem_classes=["prose-custom"])
                analytics_lat = gr.Markdown("Loading latency...", elem_classes=["prose-custom"])
            with gr.Row():
                lat_chart = gr.Plot(label="Latency Trend")
                fb_chart = gr.Plot(label="Feedback Trend")
            analytics_runs = gr.Markdown("Loading runs...", elem_classes=["prose-custom"])
            analytics_top = gr.Markdown("Loading top queries...", elem_classes=["prose-custom"])
            csv_download = gr.DownloadButton("📥 Download CSV", variant="secondary", size="sm")
            analytics_btn = gr.Button("Refresh Analytics", variant="primary")
            analytics_outs = [
                analytics_fb,
                analytics_lat,
                lat_chart,
                fb_chart,
                analytics_runs,
                analytics_top,
                csv_download,
            ]
            analytics_btn.click(fn=handlers.analytics_fn, inputs=[analytics_range], outputs=analytics_outs)
            analytics_range.change(fn=handlers.analytics_fn, inputs=[analytics_range], outputs=analytics_outs)
