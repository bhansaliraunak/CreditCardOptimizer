from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from typing import Optional

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="allow")

    # LLM Provider: "anthropic", "ollama", or "mock"
    llm_provider: str = "mock"  # Default to mock for testing without API key
    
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
    retrieval_min_relevance: float = 0.45  # Cosine similarity threshold

    # Knowledge base
    knowledge_base_dir: str = "./knowledge_base"

    # Conversation store
    db_url: str = "sqlite+aiosqlite:///./conversations.db"

settings = Settings()

# Made with Bob
