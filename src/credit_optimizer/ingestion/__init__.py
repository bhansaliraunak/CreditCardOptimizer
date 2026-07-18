"""
Ingestion Module

Consolidated document acquisition and processing pipeline.
Handles fetching, parsing, chunking, and preparing documents for the vector store.
"""

# Acquisition components
from .web_fetcher import WebFetcher
from .pdf_fetcher import PDFFetcher
from .content_hasher import ContentHasher
from .fetch_queue import FetchQueue

# Processing components
from .models import DocumentChunk, ChunkMetadata, ParsedDocument
from .parser import DocumentParser
from .chunker import SemanticChunker
from .metadata_tagger import MetadataTagger
from .validator import AuthorityValidator, ValidationError
from .embedder import Embedder


def __getattr__(name):
    if name == "IngestionPipeline":
        from .ingestion_pipeline import IngestionPipeline
        return IngestionPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    # Acquisition
    "WebFetcher",
    "PDFFetcher",
    "ContentHasher",
    "FetchQueue",
    # Processing
    "DocumentChunk",
    "ChunkMetadata",
    "ParsedDocument",
    "DocumentParser",
    "SemanticChunker",
    "MetadataTagger",
    "AuthorityValidator",
    "ValidationError",
    # Pipeline
    "Embedder",
    "IngestionPipeline",
]

# Made with Bob
