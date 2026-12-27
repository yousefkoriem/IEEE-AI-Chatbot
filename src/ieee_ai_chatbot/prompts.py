"""Compatibility shim — implementation moved to ``ieee_ai_chatbot.agents.prompts``."""

from .agents.prompts import (
    CONTEXT_AVAILABLE_INSTRUCTION,
    DEFAULT_SYSTEM_PROMPT,
    NO_CONTEXT_INSTRUCTION,
    TOOL_AGENT_SYSTEM_PROMPT,
    PromptConfig,
    build_prompt_config,
    build_system_prompt,
    build_user_prompt,
    validate_prompt_config,
)

__all__ = [
    "CONTEXT_AVAILABLE_INSTRUCTION",
    "DEFAULT_SYSTEM_PROMPT",
    "NO_CONTEXT_INSTRUCTION",
    "PromptConfig",
    "TOOL_AGENT_SYSTEM_PROMPT",
    "build_prompt_config",
    "build_system_prompt",
    "build_user_prompt",
    "validate_prompt_config",
]
