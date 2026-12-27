"""Agents layer: unified BaseChatAgent hierarchy, prompts, tools, and factory."""

from .base import BaseChatAgent
from .factory import AgentFactory
from .prompts import (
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
from .rag_agent import SUGGESTION_SYSTEM_PROMPT, RAGAgent
from .tool_agent import ToolCallingRAGAgent
from .tools import AgentToolFactory, format_tool_context

__all__ = [
    "AgentFactory",
    "AgentToolFactory",
    "BaseChatAgent",
    "CONTEXT_AVAILABLE_INSTRUCTION",
    "DEFAULT_SYSTEM_PROMPT",
    "NO_CONTEXT_INSTRUCTION",
    "PromptConfig",
    "RAGAgent",
    "SUGGESTION_SYSTEM_PROMPT",
    "TOOL_AGENT_SYSTEM_PROMPT",
    "ToolCallingRAGAgent",
    "build_prompt_config",
    "build_system_prompt",
    "build_user_prompt",
    "format_tool_context",
    "validate_prompt_config",
]
