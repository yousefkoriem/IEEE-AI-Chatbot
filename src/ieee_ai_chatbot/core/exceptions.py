"""Domain exception hierarchy for IEEE AI Chatbot."""

from __future__ import annotations


class ChatbotError(Exception):
    """Base exception for all application-level errors."""


class ConfigurationError(ChatbotError, ValueError):
    """Raised when environment settings or component configuration are invalid."""


class QuotaExceededError(ChatbotError, RuntimeError):
    """Raised when primary and fallback LLM models exhaust rate/quota limits.

    Inherits from ``RuntimeError`` so HTTP boundary handlers catching
    ``RuntimeError`` continue to translate quota errors into HTTP 503.
    """


class UnsupportedDocumentError(ChatbotError, ValueError):
    """Raised when no registered document extractor handles a file suffix."""
