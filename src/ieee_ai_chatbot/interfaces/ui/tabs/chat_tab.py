"""Chat tab builder."""

from __future__ import annotations

from typing import Any

import gradio as gr

from ..handlers import UIHandlers


def build_chat_tab(demo: gr.Blocks, handlers: UIHandlers, state: dict[str, Any]) -> None:
    conv_id_state = state["conv_id_state"]
    session_key_state = state["session_key_state"]
    current_run_id = state["current_run_id"]
    current_sources = state["current_sources"]
    current_confidence = state["current_confidence"]
    current_suggestions = state["current_suggestions"]
    current_chunk_ids = state["current_chunk_ids"]
    current_share_id = state["current_share_id"]

    with gr.Tab("💬 Chat"):
        with gr.Row():
            with gr.Column(scale=1, elem_classes=["sidebar-container"], min_width=280):
                gr.Markdown("## 💬 Conversations", elem_classes=["control-header"])
                with gr.Row():
                    new_chat_btn = gr.Button("+ New Chat", variant="primary", size="sm")
                    refresh_conv_btn = gr.Button("🔄", size="sm", scale=0)
                conv_selector = gr.Radio(
                    choices=[],
                    label="",
                    info="Select a conversation to load",
                    interactive=True,
                    visible=True,
                )

                gr.HTML("<hr style='border-color: rgba(255,255,255,0.1); margin: 15px 0;'>")

                gr.Markdown("### 📊 Status", elem_classes=["prose-custom"])
                status_output = gr.Markdown("Click refresh to load agent status.", elem_classes=["prose-custom"])
                status_button = gr.Button("Refresh Status", variant="primary")
                status_button.click(fn=handlers.status_fn, inputs=None, outputs=[status_output])

                gr.HTML("<hr style='border-color: rgba(255,255,255,0.1); margin: 15px 0;'>")

                gr.Markdown("### 📚 Knowledge Base", elem_classes=["prose-custom"])
                kb_output = gr.Markdown(
                    "Click refresh to load knowledge base stats.",
                    elem_classes=["prose-custom"],
                )
                kb_button = gr.Button("Refresh KB Stats", variant="primary")
                kb_button.click(fn=handlers.kb_stats_fn, inputs=None, outputs=[kb_output])

            with gr.Column(scale=3, min_width=500):
                welcome_container = gr.Column(visible=True)
                with welcome_container:
                    gr.Markdown("Ask anything about IEEE Beni Suef", elem_classes=["welcome-title"])
                    gr.Markdown(
                        "Societies, chapters, events — I'll search the knowledge base and give you accurate answers.",
                        elem_classes=["welcome-subtitle"],
                    )
                    with gr.Row():
                        card1 = gr.Button("IEEE Beni Suef", elem_classes=["suggestion-card"])
                        card2 = gr.Button("Computer Society", elem_classes=["suggestion-card"])
                        card3 = gr.Button("CIS Society", elem_classes=["suggestion-card"])
                        card4 = gr.Button("AESH & Events", elem_classes=["suggestion-card"])

                chatbot = gr.Chatbot(label="Conversation", elem_classes=["chatbot-container"], height=440)

                with gr.Row(elem_classes=["input-row"]):
                    msg_box = gr.Textbox(
                        placeholder="Ask a question about IEEE Beni Suef...",
                        show_label=False,
                        elem_classes=["input-textbox"],
                        container=False,
                        scale=9,
                    )
                    submit_btn = gr.Button("➤", elem_classes=["send-btn"], scale=1)

                with gr.Row(elem_classes=["feedback-row"]):
                    upvote_btn = gr.Button("👍 Useful", elem_classes=["feedback-btn"], size="sm")
                    downvote_btn = gr.Button("👎 Unhelpful", elem_classes=["feedback-btn"], size="sm")
                    regenerate_btn = gr.Button("🔄 Regenerate", elem_classes=["feedback-btn"], size="sm")
                    edit_btn = gr.Button("✏️ Edit", elem_classes=["feedback-btn"], size="sm")
                    share_btn = gr.Button("🔗 Share", elem_classes=["feedback-btn"], size="sm")
                    clear_btn = gr.Button("🗑️ Clear", elem_classes=["clear-btn"], size="sm")

                feedback_status = gr.Markdown(visible=False)
                share_output = gr.Markdown(visible=True, elem_classes=["prose-custom"])

        bot_outputs = [
            chatbot,
            current_run_id,
            current_sources,
            current_confidence,
            conv_id_state,
            current_suggestions,
            current_chunk_ids,
        ]

        demo.load(
            fn=handlers.init_session,
            inputs=None,
            outputs=[conv_id_state, session_key_state, chatbot, conv_selector],
            queue=False,
        )
        conv_selector.change(
            fn=handlers.load_conversation,
            inputs=[conv_selector, session_key_state],
            outputs=[conv_id_state, chatbot, welcome_container],
        )

        msg_box.submit(
            fn=handlers.user_turn,
            inputs=[msg_box, chatbot, conv_id_state, session_key_state],
            outputs=[msg_box, chatbot, conv_id_state],
            queue=False,
        ).then(
            fn=handlers.bot_turn,
            inputs=[chatbot, conv_id_state, session_key_state],
            outputs=bot_outputs,
        )
        submit_btn.click(
            fn=handlers.user_turn,
            inputs=[msg_box, chatbot, conv_id_state, session_key_state],
            outputs=[msg_box, chatbot, conv_id_state],
            queue=False,
        ).then(
            fn=handlers.bot_turn,
            inputs=[chatbot, conv_id_state, session_key_state],
            outputs=bot_outputs,
        )

        for card in (card1, card2, card3, card4):
            card.click(
                fn=handlers.click_card,
                inputs=[card, chatbot, conv_id_state, session_key_state],
                outputs=[chatbot, welcome_container, conv_id_state],
                queue=False,
            ).then(
                fn=handlers.bot_turn,
                inputs=[chatbot, conv_id_state, session_key_state],
                outputs=bot_outputs,
            )

        clear_btn.click(
            fn=handlers.new_or_clear_chat,
            inputs=[session_key_state],
            outputs=[chatbot, welcome_container, conv_id_state, conv_selector],
            queue=False,
        )
        new_chat_btn.click(
            fn=handlers.new_or_clear_chat,
            inputs=[session_key_state],
            outputs=[chatbot, welcome_container, conv_id_state, conv_selector],
            queue=False,
        )
        refresh_conv_btn.click(
            fn=handlers.refresh_conv_list,
            inputs=[session_key_state, conv_id_state],
            outputs=[conv_selector],
        )
        regenerate_btn.click(
            fn=handlers.regenerate_last,
            inputs=[chatbot, conv_id_state, session_key_state],
            outputs=bot_outputs,
            queue=False,
        )
        edit_btn.click(
            fn=handlers.edit_last,
            inputs=[chatbot],
            outputs=[chatbot, msg_box],
            queue=False,
        )
        share_btn.click(
            fn=handlers.share_last_answer,
            inputs=[chatbot, current_sources, current_confidence],
            outputs=[share_output, current_share_id],
            queue=False,
        )
        upvote_btn.click(
            fn=lambda r, c: handlers.handle_feedback(r, c, 1.0),
            inputs=[current_run_id, current_chunk_ids],
            outputs=[feedback_status],
        )
        downvote_btn.click(
            fn=lambda r, c: handlers.handle_feedback(r, c, 0.0),
            inputs=[current_run_id, current_chunk_ids],
            outputs=[feedback_status],
        )
