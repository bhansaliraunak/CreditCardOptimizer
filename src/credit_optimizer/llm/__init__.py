"""LLM abstraction layer supporting multiple providers."""

from .base import BaseLLM, MockLLM, OllamaLLM, AnthropicLLM, get_llm

# Alias for backward compatibility
LLMProvider = get_llm

__all__ = [
    "BaseLLM",
    "MockLLM",
    "OllamaLLM",
    "AnthropicLLM",
    "get_llm",
    "LLMProvider",
]
