"""
Retrieval Engine Module

Authority-aware, conflict-detecting retrieval from the knowledge store.
Implements multi-collection search with composite ranking.
"""

from .models import (
    RetrievalQuery,
    RetrievalResult,
    RetrievedChunk,
    ConflictInfo,
)
from .retriever import RetrievalEngine

__all__ = [
    "RetrievalQuery",
    "RetrievalResult",
    "RetrievedChunk",
    "ConflictInfo",
    "RetrievalEngine",
]

# Made with Bob
