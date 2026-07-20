"""
Ingestion Pipeline Orchestrator.

Entry point for adding new knowledge to the system.
Called by humans (or a cron job) when:
- A new card is added
- A devaluation notice is published
- An offer goes live
- A policy changes

Usage:
    python -m credit_optimizer.ingestion.ingestion_pipeline ingest ./knowledge_base/updates/axis-atlas/2025-02-update.md
    python -m credit_optimizer.ingestion.ingestion_pipeline ingest-all ./knowledge_base/
    python -m credit_optimizer.ingestion.ingestion_pipeline ingest-url https://bank.com/policy-update
"""

import sys
from pathlib import Path
from .parser import DocumentParser
from .chunker import SemanticChunker
from .embedder import Embedder
from ..vector_store.store import VectorStore
from ..registry.authority_tiers import infer_authority_tier
import structlog

log = structlog.get_logger()


class IngestionPipeline:

    def __init__(self):
        self._parser = DocumentParser()
        self._chunker = SemanticChunker()
        self._embedder = Embedder()
        self._store = VectorStore()

    def ingest_file(self, path: str | Path) -> int:
        """
        Ingest a single document file into the vector store.
        Returns number of chunks stored.
        """
        path = Path(path)
        log.info("ingesting_document", path=str(path))

        text, metadata = self._parser.parse(path)
        self._enrich_authority(metadata)
        chunks = self._chunker.chunk(text, metadata)

        if not chunks:
            log.warning("no_chunks_produced", path=str(path))
            return 0

        texts = [c.text for c in chunks]
        embeddings = self._embedder.embed_batch(texts)
        ids = [c.chunk_id for c in chunks]
        metas = [c.metadata for c in chunks]

        collection = self._resolve_collection(metadata)
        self._store.upsert(collection, ids=ids, embeddings=embeddings, texts=texts, metadatas=metas)

        log.info("ingestion_complete", path=str(path), chunks=len(chunks), collection=collection)
        return len(chunks)

    def ingest_url(self, url: str, extra_metadata: dict | None = None) -> int:
        text, metadata = self._parser.parse(url)
        if extra_metadata:
            metadata.update(extra_metadata)
        return self._ingest_text(text, metadata)

    def ingest_directory(self, directory: str | Path) -> dict:
        """Ingest all .md and .pdf files in a directory tree."""
        directory = Path(directory)
        results = {}
        for path in sorted(directory.rglob("*.md")) + sorted(directory.rglob("*.pdf")):
            try:
                count = self.ingest_file(path)
                results[str(path)] = count
            except Exception as e:
                log.error("ingestion_failed", path=str(path), error=str(e))
                results[str(path)] = 0
        return results

    def _ingest_text(self, text: str, metadata: dict) -> int:
        self._enrich_authority(metadata)
        chunks = self._chunker.chunk(text, metadata)
        texts = [c.text for c in chunks]
        embeddings = self._embedder.embed_batch(texts)
        collection = self._resolve_collection(metadata)
        self._store.upsert(
            collection,
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            texts=texts,
            metadatas=[c.metadata for c in chunks],
        )
        return len(chunks)

    def _enrich_authority(self, metadata: dict) -> None:
        """
        Attach an ``authority_tier`` to document metadata so downstream
        authority-aware ranking can differentiate sources. Skips inference if a
        tier was already provided (e.g. in front matter).
        """
        if metadata.get("authority_tier") is not None:
            return
        metadata["authority_tier"] = infer_authority_tier(
            document_type=str(metadata.get("document_type", "")),
            source=str(metadata.get("source", metadata.get("source_url", ""))),
            reference_type=str(metadata.get("reference_type", "")),
        )

    def _resolve_collection(self, metadata: dict) -> str:
        """Route document to correct collection based on document_type metadata."""
        doc_type = metadata.get("document_type", "card_facts")
        mapping = {
            "card_profile": "card_facts",
            "base_rewards": "card_facts",
            "optimization": "card_facts",
            "reference": "card_facts",
            "policy_update": "card_updates",
            "milestone": "card_milestones",
            "limited_offer": "merchant_offers",
            "redemption": "redemption_paths",
        }
        return mapping.get(doc_type, "card_facts")


def ingest_cli():
    """CLI entry point: `ingest <path-or-url>`"""
    if len(sys.argv) < 3:
        print("Usage: ingest [file|url|all] <path-or-url>")
        sys.exit(1)

    pipeline = IngestionPipeline()
    command = sys.argv[1]

    if command == "file":
        count = pipeline.ingest_file(sys.argv[2])
        print(f"✓ Ingested {count} chunks")
    elif command == "url":
        count = pipeline.ingest_url(sys.argv[2])
        print(f"✓ Ingested {count} chunks from URL")
    elif command == "all":
        results = pipeline.ingest_directory(sys.argv[2])
        total = sum(results.values())
        print(f"✓ Ingested {total} chunks from {len(results)} files")


if __name__ == "__main__":
    ingest_cli()

# Made with Bob
