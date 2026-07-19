from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import model_validator
from pathlib import Path
from typing import Optional

# Repo root = two levels up from this file (src/credit_optimizer/config.py)
_REPO_ROOT = Path(__file__).resolve().parents[2]

# Always resolve .env relative to the repo root, regardless of working directory
_ENV_FILE = _REPO_ROOT / ".env"


def _abs(p: str) -> str:
    """Resolve a path relative to the repo root if it is not already absolute."""
    path = Path(p)
    if path.is_absolute():
        return str(path)
    return str(_REPO_ROOT / path)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(_ENV_FILE), extra="allow")

    # LLM Provider: "anthropic" or "ollama"
    llm_provider: str = "ollama"

    # Anthropic settings (only needed if llm_provider="anthropic")
    anthropic_api_key: Optional[str] = None
    llm_model: str = "claude-sonnet-4-20250514"
    llm_max_tokens: int = 1500

    # Ollama settings (only needed if llm_provider="ollama")
    ollama_model: str = "4skl/gemma4-e4b-mtp:latest"
    ollama_base_url: str = "http://localhost:11434"

    # Vector store
    chroma_persist_dir: str = "chroma_store"
    embedding_model: str = "all-MiniLM-L6-v2"    # Local, no API cost

    # Retrieval
    retrieval_top_k: int = 8          # Chunks per query
    retrieval_min_relevance: float = 0.20  # Cosine similarity threshold

    # Knowledge base
    knowledge_base_dir: str = "knowledge_base"

    # Conversation store
    db_url: str = f"sqlite+aiosqlite:///{_REPO_ROOT / 'conversations.db'}"

    @model_validator(mode="after")
    def _resolve_paths(self) -> "Settings":
        """Force chroma_persist_dir and knowledge_base_dir to absolute paths
        anchored at the repo root, regardless of CWD or what .env contains."""
        self.chroma_persist_dir = _abs(self.chroma_persist_dir)
        self.knowledge_base_dir = _abs(self.knowledge_base_dir)
        return self


settings = Settings()

# Made with Bob
