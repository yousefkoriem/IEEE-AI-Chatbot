"""Gradio chat interface for the IEEE BSU Student Branch AI Chatbot."""

import logging
import uuid

import gradio as gr
from langchain_core.messages import AIMessage, AIMessageChunk

from ui.theme import IEEETheme, CUSTOM_CSS

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

WELCOME_MESSAGE = """## 🤖 IEEE BSU AI Assistant

Ask me about the branch, committees, events, membership, or general IEEE topics.
"""

EXAMPLE_QUESTIONS = [
    "What is IEEE BSU Student Branch?",
    "What committees does the branch have?",
    "What upcoming events are planned?",
    "How can I join IEEE?",
    "Tell me about the Computer Society chapter",
]


class GradioUI:
    """Rich Gradio chat interface with IEEE theming and API endpoints."""

    def __init__(self, agent, vectorstore=None):
        self.agent = agent
        self.vectorstore = vectorstore
        self._chatbot = None
        self._msg = None
        self._session_id = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_text(content) -> str:
        """Safely extract text from message content."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, str):
                    parts.append(p)
                elif isinstance(p, dict) and "text" in p:
                    parts.append(p["text"])
            return "".join(parts)
        return str(content) if content else ""

    # ------------------------------------------------------------------
    # Chat handler — stream_mode="messages"
    # ------------------------------------------------------------------

    def _chat(self, message: str, history: list[dict], session_id: str):
        """Process a user message and stream only the final AI answer."""
        if not message or not message.strip():
            yield history, ""
            return

        # Send only the new turn; MemorySaver tracks prior turns per thread_id.
        messages = [("human", message)]

        config = {"configurable": {"thread_id": session_id}}

        full_response = ""
        try:
            for event in self.agent.stream(messages, config=config):
                # stream_mode="messages" yields (message_chunk, metadata) tuples
                if isinstance(event, tuple) and len(event) == 2:
                    msg_chunk, _metadata = event
                else:
                    continue

                # Skip internal middleware nodes (e.g. SummarizationMiddleware.before_model)
                node = _metadata.get("langgraph_node") if isinstance(_metadata, dict) else None
                if node is not None and node != "model":
                    continue

                # Only show AIMessage / AIMessageChunk text content
                if not isinstance(msg_chunk, (AIMessage, AIMessageChunk)):
                    continue
                if getattr(msg_chunk, "tool_calls", None):
                    continue

                content = self._extract_text(getattr(msg_chunk, "content", ""))
                if not content:
                    continue

                full_response += content
                yield (
                    history + [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": full_response},
                    ],
                    "",
                )

            # Fallback: if streaming gave nothing, use invoke
            if not full_response:
                result = self.agent.invoke(messages, config=config)
                if isinstance(result, dict) and "messages" in result:
                    for msg in reversed(result["messages"]):
                        if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
                            full_response = self._extract_text(msg.content)
                            break
                if not full_response:
                    full_response = "I couldn't generate a response. Please try again."

                yield (
                    history + [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": full_response},
                    ],
                    "",
                )

        except Exception as e:
            logger.exception("Chat error")
            yield (
                history + [
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": f"⚠️ Error: {e}"},
                ],
                "",
            )

    # ------------------------------------------------------------------
    # Status helpers
    # ------------------------------------------------------------------

    def _get_status_html(self) -> str:
        """Generate HTML for the sidebar status panel."""
        from config.tracing import get_tracing_status

        tracing = get_tracing_status()
        tracing_dot = "🟢" if tracing.get("enabled") else "🔴"
        tracing_text = f"Project: {tracing['project']}" if tracing.get("enabled") else "Disabled"

        kb_status = "🟢"
        kb_vectors = "N/A"
        if self.vectorstore:
            try:
                stats = self.vectorstore.get_index_stats()
                kb_vectors = f"{stats.get('total_vectors', 0):,} vectors"
            except Exception:
                kb_status = "🔴"
                kb_vectors = "Error"

        return f"""
        <div class="ieee-status-panel">
            <h4>📊 System Status</h4>
            <div class="si">🤖 <b>Model:</b> Gemini 2.5 Flash</div>
            <div class="si">🔄 <b>Fallback:</b> Flash-Lite (auto on quota)</div>
            <div class="si">{kb_status} <b>KB:</b> {kb_vectors}</div>
            <div class="si">{tracing_dot} <b>Tracing:</b> {tracing_text}</div>
        </div>
        """

    def _health_check(self) -> str:
        return "ok"

    def _status_check(self) -> dict:
        result = {
            "model": "gemini-2.5-flash",
            "fallback": "gemini-2.5-flash-lite",
            "status": "healthy",
        }
        if self.vectorstore:
            try:
                result["knowledge_base"] = self.vectorstore.get_index_stats()
            except Exception as e:
                result["knowledge_base"] = {"error": str(e)}
        return result

    # ------------------------------------------------------------------
    # Build the Gradio app
    # ------------------------------------------------------------------

    def build(self) -> gr.Blocks:
        """Construct and return the Gradio Blocks application."""
        self._theme = IEEETheme()

        with gr.Blocks(
            title="IEEE BSU AI Chatbot",
            analytics_enabled=False,
        ) as demo:

            # Session state
            session_id = gr.State(value=lambda: str(uuid.uuid4()))

            # ---- Header ----
            gr.HTML(
                """
                <div style="text-align:center;padding:14px 0 6px;">
                    <h1 style="color:#00629B;margin:0;font-family:Montserrat,sans-serif;font-size:1.6rem;">
                        🤖 IEEE BSU AI Assistant
                    </h1>
                    <p style="margin:4px 0 0;font-size:0.88rem;opacity:.75;">
                        IEEE Beni-Suef University Student Branch • Egypt Section • Region 8
                    </p>
                </div>
                """
            )

            with gr.Row():
                # ---- Main chat column ----
                with gr.Column(scale=4):
                    chatbot = gr.Chatbot(
                        value=[],
                        height=500,
                        show_label=False,
                        placeholder=WELCOME_MESSAGE,
                    )

                    with gr.Row():
                        msg = gr.Textbox(
                            placeholder="Ask me about IEEE BSU...",
                            show_label=False,
                            scale=5,
                            container=False,
                        )
                        send_btn = gr.Button(
                            "Send ➤",
                            variant="primary",
                            scale=1,
                            min_width=90,
                        )

                    # Example questions — simple click-to-fill, no fn
                    gr.Examples(
                        examples=EXAMPLE_QUESTIONS,
                        inputs=msg,
                        label="💡 Try asking:",
                    )

                # ---- Sidebar ----
                with gr.Column(scale=1, min_width=240):
                    status_html = gr.HTML(value=self._get_status_html)

                    gr.Markdown("### ⚙️ Controls")
                    clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary")
                    refresh_btn = gr.Button("🔄 Refresh Status", variant="secondary")

                    gr.Markdown(
                        """
                        ---
                        ### ℹ️ About
                        LangChain · Gemini · Pinecone
                        [GitHub](https://github.com/yousefkoriem/IEEE-AI-Chatbot)
                        """
                    )

            # ---- Event handlers ----
            msg.submit(
                fn=self._chat,
                inputs=[msg, chatbot, session_id],
                outputs=[chatbot, msg],
                api_name="chat",
            )
            send_btn.click(
                fn=self._chat,
                inputs=[msg, chatbot, session_id],
                outputs=[chatbot, msg],
                api_name=False,
            )
            clear_btn.click(
                fn=lambda: ([], str(uuid.uuid4())),
                outputs=[chatbot, session_id],
                api_name=False,
            )
            refresh_btn.click(
                fn=self._get_status_html,
                outputs=[status_html],
                api_name=False,
            )

            # ---- Hidden API-only endpoints ----
            _hbtn = gr.Button(visible=False)
            _hout = gr.Textbox(visible=False)
            _hbtn.click(fn=self._health_check, outputs=[_hout], api_name="health")

            _sbtn = gr.Button(visible=False)
            _sout = gr.JSON(visible=False)
            _sbtn.click(fn=self._status_check, outputs=[_sout], api_name="status")

            # Store refs for launch
            self._demo = demo

        return demo

    def launch(self, **kwargs):
        """Launch with theme and CSS passed to launch() per Gradio 6.0 API."""
        self._demo.launch(
            theme=self._theme,
            css=CUSTOM_CSS,
            **kwargs,
        )