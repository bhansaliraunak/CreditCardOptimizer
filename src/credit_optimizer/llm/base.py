"""
Base LLM interface and implementations.

Supports multiple LLM providers:
- Anthropic Claude (requires API key)
- Ollama (local, free)
"""

from abc import ABC, abstractmethod
from typing import Optional


class BaseLLM(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    async def generate(self, system: str, prompt: str, max_tokens: int = 1000) -> str:
        """Generate text from prompt."""
        pass


class OllamaLLM(BaseLLM):
    """
    Ollama LLM provider for local models.
    Requires Ollama to be installed and running.
    """
    
    def __init__(self, model: str = "4skl/gemma4-e4b-mtp:latest", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url
    
    async def generate(self, system: str, prompt: str, max_tokens: int = 1000) -> str:
        """Generate using Ollama /api/chat endpoint."""
        try:
            import aiohttp

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": self.model,
                        "stream": False,
                        "options": {"num_predict": max_tokens},
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": prompt},
                        ],
                    },
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        return result["message"]["content"].strip()
                    else:
                        body = await response.text()
                        raise Exception(f"Ollama API error {response.status}: {body}")
        except Exception as e:
            raise Exception(f"Ollama connection failed: {e}. Is Ollama running?")


class AnthropicLLM(BaseLLM):
    """Anthropic Claude provider (requires API key)."""
    
    def __init__(self, api_key: str, model: str = "claude-sonnet-4-20250514"):
        from anthropic import AsyncAnthropic
        self.client = AsyncAnthropic(api_key=api_key)
        self.model = model
    
    async def generate(self, system: str, prompt: str, max_tokens: int = 1000) -> str:
        """Generate using Anthropic API."""
        response = await self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()


def get_llm(provider: Optional[str] = None) -> BaseLLM:
    """
    Factory function to get appropriate LLM based on configuration.

    Args:
        provider: "anthropic" or "ollama". If None, reads from settings.

    Returns:
        BaseLLM instance
    """
    from ..config import settings

    resolved = provider or settings.llm_provider

    if resolved == "anthropic":
        if not settings.anthropic_api_key or settings.anthropic_api_key == "your_api_key_here":
            raise ValueError(
                "ANTHROPIC_API_KEY is required when using LLM_PROVIDER=anthropic."
            )
        return AnthropicLLM(settings.anthropic_api_key, settings.llm_model)
    elif resolved == "ollama":
        return OllamaLLM(settings.ollama_model, settings.ollama_base_url)
    else:
        raise ValueError(
            f"Unknown LLM provider: '{resolved}'. "
            "Set LLM_PROVIDER=ollama or LLM_PROVIDER=anthropic in your .env file."
        )

# Made with Bob
