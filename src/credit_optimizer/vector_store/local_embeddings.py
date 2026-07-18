"""Small deterministic embedding fallback for offline development."""

from __future__ import annotations

import hashlib
import math
import re


class EmbeddingVector(list):
    """List with a SentenceTransformer-like ``tolist`` method."""

    def tolist(self) -> list[float]:
        return list(self)


class EmbeddingMatrix(list):
    """Nested list with a SentenceTransformer-like ``tolist`` method."""

    def tolist(self) -> list[list[float]]:
        return [list(row) for row in self]


class HashEmbeddingModel:
    """Deterministic bag-of-words hashing model used when ST cannot load."""

    def __init__(self, dimensions: int = 384):
        self.dimensions = dimensions

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimensions

    def encode(self, texts: str | list[str], normalize_embeddings: bool = True, **_: object):
        if isinstance(texts, str):
            return self._embed(texts, normalize_embeddings)
        return EmbeddingMatrix(self._embed(text, normalize_embeddings) for text in texts)

    def _embed(self, text: str, normalize: bool) -> EmbeddingVector:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign

        if normalize:
            norm = math.sqrt(sum(value * value for value in vector))
            if norm:
                vector = [value / norm for value in vector]

        return EmbeddingVector(vector)
