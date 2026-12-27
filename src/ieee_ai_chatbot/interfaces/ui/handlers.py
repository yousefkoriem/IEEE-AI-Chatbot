"""Controller encapsulating Gradio UI callbacks backed by AppContainer."""

from __future__ import annotations

import json
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import gradio as gr

from ...container import AppContainer
from .helpers import extract_session_key, get_admin_info, render_share, toast_html
from .history import history_to_text, normalize_history, strip_ui_artifacts


class UIHandlers:
    """Separates UI event logic from Gradio layout declarations."""

    def __init__(self, container: AppContainer) -> None:
        self.container = container
        self.settings = container.settings
        self.agent = container.agent
        self.chat_history = container.chat_history
        self.shares = container.shares
        self.rate_limiter = container.rate_limiter
        self.stats = container.stats_service
        self.ingestion = container.ingestion_service
        self.analytics = container.analytics_service
        self.ingestion_log: deque[str] = deque(maxlen=100)

    def log_ingestion(self, action: str, detail: str, status: str = "info") -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.ingestion_log.append(f"[{timestamp}] [{status.upper()}] {action}: {detail}")

    def check_rate_limit(self, key: str) -> tuple[bool, str]:
        allowed, _ = self.rate_limiter.check(key)
        return (True, "") if allowed else (False, "rate_limited")

    def chat_fn(
        self,
        message: str,
        history: list[dict[str, str]] | list[list[str]] | None = None,
        generate_suggestions: bool = False,
    ) -> tuple[str, list[str], str, str, list[str], list[str]]:
        return self.agent.answer(
            message,
            history_text=history_to_text(history),
            generate_suggestions=generate_suggestions,
        )

    def chat_api_fn(self, message: str, request: gr.Request | None = None) -> str:
        if not (message or "").strip():
            return ""
        key = extract_session_key(request)
        allowed, _ = self.check_rate_limit(key)
        if not allowed:
            return "Rate limit exceeded. Please wait before sending another message."
        conv_id = self.chat_history.get_or_create_conversation(key)
        history_items = self.chat_history.get_history(conv_id)
        answer, *_ = self.chat_fn(message, history=history_items)
        self.chat_history.auto_title(conv_id, message)
        self.chat_history.add_message(conv_id, "user", message)
        self.chat_history.add_message(conv_id, "assistant", strip_ui_artifacts(answer))
        return answer

    def chat_turn_api_fn(self, message: str, history_json: str) -> tuple[str, str]:
        try:
            parsed_history = json.loads(history_json or "[]")
        except Exception:
            parsed_history = []
        history_items = normalize_history(parsed_history)
        answer, *_ = self.chat_fn(message, history=history_items)
        updated_history = [
            *history_items,
            {"role": "user", "content": message},
            {"role": "assistant", "content": answer},
        ]
        return answer, json.dumps(updated_history, ensure_ascii=False)

    def build_conv_choices(self, session_key: str, active_conv_id: int = 0):
        convs = self.chat_history.list_conversations(session_key)
        if not convs:
            return [], 0
        choices = []
        found_active = False
        for c in convs:
            choices.append((c["title"][:45], c["id"]))
            if c["id"] == active_conv_id:
                found_active = True
        if not found_active:
            active_conv_id = convs[0]["id"]
        return choices, active_conv_id

    def init_session(self, request: gr.Request | None):
        key = extract_session_key(request)
        conv_id = self.chat_history.get_or_create_conversation(key)
        history = self.chat_history.get_history(conv_id)
        hist_for_chatbot = [{"role": m["role"], "content": m["content"]} for m in history]
        choices, active_id = self.build_conv_choices(key, conv_id)
        return conv_id, key, hist_for_chatbot, gr.update(choices=choices, value=active_id)

    def load_conversation(self, conv_id: int, session_key: str):
        if not conv_id:
            conv_id = self.chat_history.get_or_create_conversation(session_key)
        history = self.chat_history.get_history(conv_id)
        hist_for_chatbot = [{"role": m["role"], "content": m["content"]} for m in history]
        return conv_id, hist_for_chatbot, gr.update(visible=len(hist_for_chatbot) == 0)

    def user_turn(self, user_message: str, history: list[dict], conv_id: int, session_key: str):
        if not user_message.strip():
            return "", history, conv_id
        allowed, _ = self.check_rate_limit(session_key)
        if not allowed:
            return (
                "",
                history
                + [
                    {"role": "user", "content": user_message},
                    {"role": "assistant", "content": "Rate limit exceeded. Please wait before sending another message."},
                ],
                conv_id,
            )
        self.chat_history.auto_title(conv_id, user_message)
        self.chat_history.add_message(conv_id, "user", user_message)
        return "", history + [{"role": "user", "content": user_message}], conv_id

    def bot_turn(self, history: list[dict], conv_id: int, session_key: str):
        user_message = history[-1]["content"]
        history_text = history_to_text(history[:-1])
        history.append({"role": "assistant", "content": ""})

        run_id = ""
        sources: list[str] = []
        final_confidence = ""
        final_suggestions: list[str] = []
        chunk_ids: list[str] = []
        html_answer = ""

        for chunk, src, r_id, conf, sugg, html_a, cids in self.agent.answer_stream(
            user_message,
            history_text=history_text,
        ):
            run_id = r_id
            sources = src
            final_confidence = conf or ""
            if sugg:
                final_suggestions = sugg
            if html_a:
                html_answer = html_a
            if cids:
                chunk_ids = cids
            history[-1]["content"] += chunk
            yield history, run_id, sources, final_confidence, conv_id, final_suggestions, chunk_ids

        msg = html_answer or history[-1]["content"]
        history[-1]["content"] = msg
        self.chat_history.add_message(conv_id, "assistant", strip_ui_artifacts(msg))
        yield history, run_id, sources, final_confidence, conv_id, final_suggestions, chunk_ids

    def click_card(self, card_val: str, history: list[dict], conv_id: int, session_key: str):
        self.chat_history.auto_title(conv_id, card_val)
        self.chat_history.add_message(conv_id, "user", card_val)
        return history + [{"role": "user", "content": card_val}], gr.update(visible=False), conv_id

    def new_or_clear_chat(self, session_key: str):
        conv_id = self.chat_history.create_new_conversation(session_key)
        choices, active_id = self.build_conv_choices(session_key, conv_id)
        return [], gr.update(visible=True), conv_id, gr.update(choices=choices, value=active_id)

    def refresh_conv_list(self, session_key: str, active_conv_id: int):
        choices, active_id = self.build_conv_choices(session_key, active_conv_id)
        return gr.update(choices=choices, value=active_id)

    def regenerate_last(self, history: list[dict], conv_id: int, session_key: str):
        if len(history) < 2:
            return
        history = history[:-1]
        last_user_msg = history[-1]["content"] if history else ""
        if not last_user_msg:
            return
        conv_id = self.chat_history.get_or_create_conversation(session_key)
        yield from self.bot_turn(history, conv_id, session_key)

    def edit_last(self, history: list[dict]):
        if len(history) < 2:
            return history, ""
        last_user = history[-2]["content"]
        return history[:-2], last_user

    def share_last_answer(self, history: list[dict], sources: list[str], confidence: str):
        if not history or len(history) < 2:
            return gr.update(value="", visible=True), ""
        question = history[-2]["content"] if history[-2]["role"] == "user" else ""
        answer = history[-1]["content"] if history[-1]["role"] == "assistant" else ""
        if not answer:
            return gr.update(value="Nothing to share.", visible=True), ""
        share_id = self.shares.create_share(question, answer, sources, confidence)
        return gr.update(value=f"✅ Shared! ID: `{share_id}`", visible=True), share_id

    def handle_feedback(self, run_id: str, chunk_ids: list[str], score: float) -> str:
        if not run_id:
            return toast_html("No response to evaluate yet.", "warning")
        success = self.agent.submit_feedback(run_id, score=score)
        for cid in chunk_ids or []:
            self.chat_history.record_chunk_feedback(cid, 1 if score >= 0.5 else -1)
        if success:
            return toast_html("Feedback sent! Thank you.", "success")
        return toast_html("Failed to send feedback. Check LangSmith tracing.", "error")

    def status_fn(self) -> str:
        return "\n".join(f"- {k}: {v}" for k, v in self.agent.status().items())

    def kb_stats_fn(self) -> str:
        stats = self.stats.get_kb_stats()
        lines = [
            f"**Total Sources:** {stats['total_sources']}",
            f"**Total Chunks:** {stats['total_chunks']}",
            f"**Last Sync:** {stats['last_sync']}",
            "",
            "**Origins:**",
            f"- Local: {stats['origins'].get('local', 0)}",
            f"- Upload: {stats['origins'].get('upload', 0)}",
            f"- Website: {stats['origins'].get('website', 0)}",
            "",
            "**Sources:**",
        ]
        lines.extend(f"- {src}" for src in stats["source_names"])
        return "\n".join(lines)

    def upload_fn(self, files: list[Any] | None, progress: gr.Progress = gr.Progress()) -> str:
        if not files:
            return toast_html("No files selected.", "warning")
        progress(0.0, desc="Preparing files...")
        try:
            paths = [str(Path(file.name).resolve()) for file in files]
            total = len(paths)
            indexed = skipped = deleted = 0
            self.log_ingestion("Upload", f"Processing {total} file(s)", "info")
            for i, p in enumerate(paths):
                fname = Path(p).name
                progress((i + 1) / total, desc=f"Processing {i + 1}/{total}: {fname}")
                result = self.ingestion.ingest_files([p], origin="upload")
                indexed += result["indexed"]
                skipped += result["skipped"]
                deleted += result["deleted"]
                self.log_ingestion(
                    "Upload",
                    f"{fname}: {result['indexed']} chunks indexed",
                    "success" if result["indexed"] else "warning",
                )
            msg = f"Indexed: {indexed} | Skipped: {skipped} | Deleted: {deleted}"
            progress(1.0, desc="Done!")
            return toast_html(msg, "success" if indexed > 0 else "info")
        except Exception as error:
            self.log_ingestion("Upload", f"Failed: {error}", "error")
            return toast_html(f"Upload indexing failed: {error}", "error")

    def sync_fn(self, progress: gr.Progress = gr.Progress()) -> str:
        progress(0.0, desc="Scanning local directories...")
        self.log_ingestion("Sync", "Started local doc sync", "info")
        try:
            result = self.ingestion.sync_local_docs()
            msg = (
                f"Synced {result.get('total_files', 0)} files | "
                f"Indexed: {result['indexed']} | Deleted: {result['deleted']}"
            )
            progress(1.0, desc="Done!")
            self.log_ingestion("Sync", msg, "success" if result["indexed"] > 0 else "info")
            return toast_html(msg, "success" if result["indexed"] > 0 else "info")
        except Exception as error:
            self.log_ingestion("Sync", f"Failed: {error}", "error")
            return toast_html(f"Local sync failed: {error}", "error")

    def website_fn(self, url: str, max_pages: int, progress: gr.Progress = gr.Progress()) -> str:
        target_url = (url or self.settings.website_default_url).strip()
        if not target_url:
            return toast_html("Website URL is required.", "warning")
        progress(0.0, desc="Starting crawl...")
        self.log_ingestion("Crawl", f"Starting crawl: {target_url}", "info")
        try:
            pages_limit = max(1, int(max_pages or self.settings.website_max_pages))
            result = self.ingestion.ingest_website(start_url=target_url, max_pages=pages_limit)
            msg = (
                f"Crawled {result['total_pages']} pages | "
                f"Indexed: {result['indexed']} | Deleted: {result['deleted']}"
            )
            progress(1.0, desc="Done!")
            self.log_ingestion("Crawl", f"Completed: {result['total_pages']} pages from {target_url}", "success")
            return toast_html(msg, "success" if result["indexed"] > 0 else "info")
        except Exception as error:
            self.log_ingestion("Crawl", f"Failed: {error}", "error")
            return toast_html(f"Website crawl failed: {error}", "error")

    def text_ingest_fn(self, text: str, source_name: str, progress: gr.Progress = gr.Progress()) -> str:
        if not text.strip():
            return toast_html("Text cannot be empty.", "warning")
        progress(0.0, desc="Indexing text...")
        target_source = source_name.strip() or "Raw Text Input"
        self.log_ingestion("Text", f"Ingesting: {target_source}", "info")
        try:
            result = self.ingestion.ingest_text(text, target_source)
            msg = f"Indexed {result['indexed']} chunks | Deleted old: {result['deleted']}"
            progress(1.0, desc="Done!")
            self.log_ingestion(
                "Text",
                f"{target_source}: {result['indexed']} chunks",
                "success" if result["indexed"] else "warning",
            )
            return toast_html(msg, "success" if result["indexed"] > 0 else "info")
        except Exception as error:
            self.log_ingestion("Text", f"Failed: {error}", "error")
            return toast_html(f"Text ingestion failed: {error}", "error")

    def batch_url_fn(self, urls_text: str, progress: gr.Progress = gr.Progress()) -> str:
        urls = [u.strip() for u in urls_text.strip().split("\n") if u.strip()]
        if not urls:
            return toast_html("Enter at least one URL.", "warning")
        self.log_ingestion("BatchURL", f"Starting: {len(urls)} URLs", "info")
        progress(0.0, desc=f"Processing {len(urls)} URLs...")
        try:
            result = self.ingestion.ingest_url_list(urls, progress_fn=lambda p, desc: progress(p, desc=desc))
            msg = f"Indexed: {result['indexed']} | Errors: {result['errors']} | Skipped: {result['skipped']}"
            progress(1.0, desc="Done!")
            self.log_ingestion("BatchURL", msg, "success" if result["indexed"] else "warning")
            return toast_html(msg, "success" if result["indexed"] else "warning")
        except Exception as error:
            self.log_ingestion("BatchURL", f"Failed: {error}", "error")
            return toast_html(f"Batch URL ingestion failed: {error}", "error")

    def list_sources_table(self, max_len: int = 60, code_wrap: bool = False) -> str:
        sources = self.stats.list_all_sources()
        if not sources:
            return "No sources found in the knowledge base."
        lines = ["| # | Source | Origin | Chunks |", "|---|---|---|---|"]
        for i, s in enumerate(sources, 1):
            sid = s["id"][:max_len] + "..." if len(s["id"]) > max_len else s["id"]
            label = f"`{sid}`" if code_wrap else sid
            lines.append(f"| {i} | {label} | {s['origin']} | {s['chunk_count']} |")
        return "\n".join(lines)

    def refresh_log_html(self) -> str:
        if not self.ingestion_log:
            return "<div class='prose-custom'>No ingestion activity yet.</div>"
        entries = "\n".join(
            f'<div style="font-family: JetBrains Mono, monospace; font-size: 0.78rem; '
            f'padding: 2px 0; color: var(--body-text-color-subdued);">{entry}</div>'
            for entry in list(self.ingestion_log)[-50:]
        )
        return f'<div style="max-height: 300px; overflow-y: auto;">{entries}</div>'

    def clear_log_html(self) -> str:
        self.ingestion_log.clear()
        return "<div class='prose-custom'>Log cleared.</div>"

    def vector_search_fn(self, query: str, top_k: int) -> tuple[str, list, str]:
        if not query.strip():
            return toast_html("Enter a search query.", "warning"), [], ""
        chunks = self.stats.search_chunks(query, top_k=int(top_k))
        if not chunks:
            return "No results found.", [], ""
        lines: list[str] = []
        for i, c in enumerate(chunks, 1):
            lines.append(f"**{i}. Score: {c['score']}** — *Source: {c['filename']}*")
            lines.append(f"> {c['content'][:300]}")
            lines.append("")
        lines.append("\n---\n💡 *Click a result number below and press 'View Full' to see the complete chunk.*")
        return "\n".join(lines), chunks, ""

    def view_full_chunk(self, result_idx: str, chunks: list) -> str:
        try:
            idx = int(result_idx) - 1
            if idx < 0 or idx >= len(chunks):
                return toast_html("Invalid result number.", "warning")
            c = chunks[idx]
            return f"**Full Content — Score: {c['score']}**\n*Source: `{c['filename']}`*\n\n{c['content']}"
        except ValueError:
            return toast_html("Enter a valid number.", "warning")

    def view_source_chunks_fn(self, source_id: str) -> str:
        if not source_id.strip():
            return toast_html("Enter a source ID.", "warning")
        chunks = self.stats.get_source_chunks(source_id.strip())
        if not chunks:
            return "No chunks found for this source."
        lines: list[str] = []
        for i, c in enumerate(chunks, 1):
            lines.append(f"**Chunk {i}** — `{c['chunk_id'][:16]}...`")
            lines.append(f"> {c['content'][:300]}")
            lines.append("")
        return "\n".join(lines)

    def delete_source_fn(self, source_id: str) -> str:
        if not source_id.strip():
            return toast_html("Enter a source ID to delete.", "warning")
        if self.stats.delete_source(source_id.strip()):
            return toast_html(f"Deleted source: {source_id[:60]}", "success")
        return toast_html(f"Source not found: {source_id[:60]}", "error")

    def analytics_fn(self, time_range: str) -> tuple[str, str, Any, Any, str, str, Any]:
        if not self.settings.langsmith_tracing:
            msg = "LangSmith tracing is disabled."
            return msg, msg, None, None, msg, msg, None

        fb = self.analytics.get_feedback_summary(time_range=time_range)
        fb_str = f"**Feedback:** 👍 {fb['up']} | 👎 {fb['down']} | Total: {fb['total']}"
        lat = self.analytics.get_latency_stats(time_range=time_range)
        lat_str = f"**Avg Latency ({time_range}):** {lat['avg_ms']} ms"

        runs = self.analytics.get_recent_runs(limit=10, time_range=time_range)
        if not runs:
            runs_str = "No recent runs found."
        else:
            runs_str = "| Time | Question | Latency (ms) | Feedback |\n|---|---|---|---|\n"
            runs_str += "".join(
                f"| {r['time']} | {r['question']} | {r['latency_ms']} | {r['feedback']} |\n"
                for r in runs
            )

        queries = self.analytics.get_top_queries(limit=5, time_range=time_range)
        if not queries:
            top_str = "No query data available."
        else:
            top_str = "| # | Question | Count | Avg Latency |\n|---|---|---|---|\n"
            top_str += "".join(
                f"| {i} | {q['question']} | {q['count']} | {q['avg_latency_ms']} ms |\n"
                for i, q in enumerate(queries, 1)
            )

        csv_str = self.analytics.export_runs_csv(time_range=time_range, limit=200) or ""
        lat_series = self.analytics.get_latency_timeseries(time_range=time_range)
        fb_series = self.analytics.get_feedback_timeseries(time_range=time_range)

        lat_fig = None
        fb_fig = None
        if (lat_series and len(lat_series) > 1) or (fb_series and len(fb_series) > 1):
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.dates as mdates
            import matplotlib.pyplot as plt

            if lat_series and len(lat_series) > 1:
                dates = [datetime.strptime(d["date"], "%Y-%m-%d") for d in lat_series]
                fig, ax1 = plt.subplots(figsize=(6, 2.5))
                fig.patch.set_facecolor("#1e1e2e")
                ax1.set_facecolor("#1e1e2e")
                ax1.plot(dates, [d["avg_ms"] for d in lat_series], color="#89b4fa", linewidth=2, marker="o", markersize=4)
                ax1.set_ylabel("Avg Latency (ms)", color="#cdd6f4")
                ax1.tick_params(colors="#a6adc8")
                ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
                for spine in ax1.spines.values():
                    spine.set_color("#313244")
                ax2 = ax1.twinx()
                ax2.bar(dates, [d["count"] for d in lat_series], alpha=0.3, color="#f38ba8", width=0.6, label="Runs")
                ax2.set_ylabel("Run Count", color="#cdd6f4")
                ax2.tick_params(colors="#a6adc8")
                fig.tight_layout()
                lat_fig = fig

            if fb_series and len(fb_series) > 1:
                dates = [datetime.strptime(d["date"], "%Y-%m-%d") for d in fb_series]
                ups = [d["up"] for d in fb_series]
                downs = [d["down"] for d in fb_series]
                fig, ax = plt.subplots(figsize=(6, 2.5))
                fig.patch.set_facecolor("#1e1e2e")
                ax.set_facecolor("#1e1e2e")
                ax.bar(dates, ups, color="#a6e3a1", label="👍", width=0.6, alpha=0.8)
                ax.bar(dates, downs, color="#f38ba8", label="👎", width=0.6, alpha=0.8, bottom=ups)
                ax.set_ylabel("Feedback", color="#cdd6f4")
                ax.tick_params(colors="#a6adc8")
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
                ax.legend(facecolor="#1e1e2e", labelcolor="#cdd6f4")
                for spine in ax.spines.values():
                    spine.set_color("#313244")
                fig.tight_layout()
                fb_fig = fig

        return fb_str, lat_str, lat_fig, fb_fig, runs_str, top_str, csv_str

    def admin_info(self) -> str:
        return get_admin_info(self.agent, self.settings)

    def render_share(self, share_id: str) -> str:
        return render_share(share_id, self.shares)
