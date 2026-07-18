"""
Embedder.

Converts text to dense vectors using a local sentence-transformer model.
Model is loaded once and cached — no API calls, no cost.

Swap-out point: Replace SentenceTransformer with Anthropic/OpenAI embeddings
by changing _embed_batch() only.
"""

from sentence_transformers import SentenceTransformer
from functools import lru_cache
from ..config import settings
from ..vector_store.local_embeddings import HashEmbeddingModel


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer | HashEmbeddingModel:
    try:
        return SentenceTransformer(settings.embedding_model)
    except Exception:
        return HashEmbeddingModel()


class Embedder:

    def embed(self, text: str) -> list[float]:
        model = _get_model()
        return model.encode(text, normalize_embeddings=True).tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        model = _get_model()
        embeddings = model.encode(texts, normalize_embeddings=True, batch_size=32)
        return embeddings.tolist()

# Made with Bob
