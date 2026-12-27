"""Gemini model management with automatic quota-exceeded fallback."""

import logging

from langchain_core.exceptions import ModelRateLimitError
from langchain_google_genai import ChatGoogleGenerativeAI

from config.settings import settings

logger = logging.getLogger(__name__)


class GeminiModels:
    """Primary (Flash) + fallback (Flash-Lite) Gemini models.

    ``primary_with_fallback`` transparently switches to Flash-Lite when the
    primary hits a rate-limit / quota-exceeded error (``ModelRateLimitError``).
    """

    def __init__(self):
        self.primary = ChatGoogleGenerativeAI(
            model=settings.chat_model,
            google_api_key=settings.google_api_key,
            temperature=0.2,
            max_output_tokens=settings.max_output_tokens,
            thinking_budget=settings.thinking_budget,
            max_retries=2,
        )
        self.fallback = ChatGoogleGenerativeAI(
            model=settings.lite_model,
            google_api_key=settings.google_api_key,
            temperature=0.2,
            max_output_tokens=settings.max_output_tokens,
            thinking_budget=settings.thinking_budget,
            max_retries=2,
        )

        # Automatic fallback on quota / rate-limit errors
        self.primary_with_fallback = self.primary.with_fallbacks(
            [self.fallback],
            exceptions_to_handle=(ModelRateLimitError,),
        )

        logger.info(
            "Models ready — primary: %s | fallback: %s (thinking_budget=%d, max_output_tokens=%d)",
            settings.chat_model,
            settings.lite_model,
            settings.thinking_budget,
            settings.max_output_tokens,
        )
