from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from typing import Optional

# Always resolve .env relative to the repo root, regardless of working directory
_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(_ENV_FILE), extra="allow")

    # LLM Provider: "anthropic" or "ollama"
    llm_provider: str = "ollama"
    
    # Anthropic settings (only needed if llm_provider="anthropic")
    anthropic_api_key: Optional[str] = None
    llm_model: str = "claude-sonnet-4-20250514"
    llm_max_tokens: int = 1500
    
    # Ollama settings (only needed if llm_provider="ollama")
    ollama_model: str = "llama2"
    ollama_base_url: str = "http://localhost:11434"

    # Vector store
    chroma_persist_dir: str = "./chroma_store"
    embedding_model: str = "all-MiniLM-L6-v2"    # Local, no API cost

    # Retrieval
    retrieval_top_k: int = 8          # Chunks per query
    retrieval_min_relevance: float = 0.20  # Cosine similarity threshold

    # Knowledge base
    knowledge_base_dir: str = "./knowledge_base"

    # Conversation store
    db_url: str = "sqlite+aiosqlite:///./conversations.db"

settings = Settings()

# Made with Bob
