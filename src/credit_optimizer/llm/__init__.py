"""LLM abstraction layer supporting multiple providers."""

from .base import BaseLLM, OllamaLLM, AnthropicLLM, get_llm

# Alias for backward compatibility
LLMProvider = get_llm

__all__ = [
    "BaseLLM",
    "OllamaLLM",
    "AnthropicLLM",
    "get_llm",
    "LLMProvider",
]
