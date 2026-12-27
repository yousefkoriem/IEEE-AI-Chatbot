# Compatibility shim — implementation moved to ieee_ai_chatbot.core.config.

from .core.config import Settings, configure_langsmith, langsmith_status

__all__ = ["Settings", "configure_langsmith", "langsmith_status"]
