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
from .content_hasher import ContentHasher
from .section_tagger import enrich_chunk_metadata, resolve_collection
from .contextual import contextualize_chunk_text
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
        self._hasher = ContentHasher()

    def ingest_file(self, path: str | Path) -> int:
        """
        Ingest a single document file into the vector store.
        Returns number of chunks stored.
        """
        path = Path(path)
        log.info("ingesting_document", path=str(path))

        text, metadata = self._parser.parse(path)
        self._enrich_authority(metadata)
        return self._ingest_text(text, metadata)

    def ingest_url(self, url: str, extra_metadata: dict | None = None) -> int:
        text, metadata = self._parser.parse(url)
        if extra_metadata:
            metadata.update(extra_metadata)
        self._enrich_authority(metadata)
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
        chunks = self._chunker.chunk(text, metadata)
        if not chunks:
            log.warning("no_chunks_produced", source=self._source_id(metadata))
            return 0

        # Content-based change detection: if the source is already stored with
        # an identical content hash, nothing changed — skip re-ingestion.
        content_hash = self._hasher.hash_content(text)
        source_where = self._source_where(metadata)
        if source_where is not None:
            existing_hash = self._store.get_source_content_hash(source_where)
            if existing_hash == content_hash:
                log.info("source_unchanged", source=self._source_id(metadata), chunks=0)
                return 0
            # Delete stale chunks before re-inserting so removed/shrunk sections
            # don't leave orphans behind.
            if existing_hash is not None:
                removed = self._store.delete_by_source(source_where)
                log.info("stale_chunks_removed", source=self._source_id(metadata), removed=removed)

        # Per-chunk metadata enrichment + per-section collection routing.
        by_collection: dict[str, list] = {}
        for chunk in chunks:
            enrich_chunk_metadata(chunk.metadata, metadata, chunk.text)
            chunk.metadata["content_hash"] = content_hash
            collection = resolve_collection(chunk.metadata, metadata)
            by_collection.setdefault(collection, []).append(chunk)

        total = 0
        for collection, group in by_collection.items():
            texts = [c.text for c in group]
            # Embed the contextualized representation (heading + deterministic
            # context sentence prepended) while storing the clean chunk text as
            # the retrievable document.
            embed_texts = [contextualize_chunk_text(c.text, c.metadata) for c in group]
            embeddings = self._embedder.embed_batch(embed_texts)
            self._store.upsert(
                collection,
                ids=[c.chunk_id for c in group],
                embeddings=embeddings,
                texts=texts,
                metadatas=[c.metadata for c in group],
            )
            total += len(group)
            log.info("chunks_stored", collection=collection, chunks=len(group))

        return total

    def _source_id(self, metadata: dict) -> str:
        return str(metadata.get("source_path") or metadata.get("source_url") or "unknown")

    def _source_where(self, metadata: dict) -> dict | None:
        """Metadata filter that uniquely identifies a source document's chunks."""
        if metadata.get("source_path"):
            return {"source_path": str(metadata["source_path"])}
        if metadata.get("source_url"):
            return {"source_url": str(metadata["source_url"])}
        return None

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
