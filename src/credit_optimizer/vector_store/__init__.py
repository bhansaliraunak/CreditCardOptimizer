"""
Vector Store Module

ChromaDB-based vector store with 5 collections for different knowledge types.
"""

from .vector_store import VectorStore, CollectionName
from .collections import COLLECTIONS

__all__ = [
    "VectorStore",
    "CollectionName",
    "COLLECTIONS",
]

# Made with Bob
