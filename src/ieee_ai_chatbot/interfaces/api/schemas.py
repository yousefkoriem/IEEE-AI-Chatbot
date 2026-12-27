"""Pydantic request/response schemas for the REST API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000, description="The user's question")
    history: list[dict] = Field(
        default_factory=list,
        description="Optional conversation history [{role, content}] — manage it yourself",
    )
    generate_suggestions: bool = Field(
        default=False, description="Include follow-up question suggestions in response"
    )


class SessionChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000, description="The user's question")
    session_key: str = Field(
        default="default",
        description=(
            "Unique session identifier (e.g. user ID or UUID). "
            "Conversation history is persisted server-side per key."
        ),
    )
    generate_suggestions: bool = Field(
        default=False, description="Include follow-up question suggestions in response"
    )


class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = []
    confidence: str = ""
    suggestions: list[str] = []
    run_id: str = ""


class HistoryResponse(BaseModel):
    session_key: str
    messages: list[dict]
