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
from .chunker import SemanticChunker, DocumentChunk
from .embedder import Embedder
from ..vector_store.vector_store import VectorStore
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

        Implements content-hash-based change detection (Fix 6):
        - Query existing chunks from this source_path
        - Delete chunks whose hash no longer matches a current chunk
        - Skip chunks that are unchanged (same hash already indexed)
        - Upsert only new or changed chunks
        Returns total number of chunks now indexed for this file.
        """
        path = Path(path)
        log.info("ingesting_document", path=str(path))

        text, metadata = self._parser.parse(path)
        self._enrich_authority(metadata)
        chunks = self._chunker.chunk(text, metadata)

        if not chunks:
            log.warning("no_chunks_produced", path=str(path))
            return 0

        collection = self._resolve_collection(metadata)
        source_id = str(path)

        # Fix 6: Load existing chunks for this source and compare hashes
        new_chunks = self._apply_change_detection(chunks, collection, source_id)

        if not new_chunks:
            log.info("no_changes_detected", path=str(path), chunks=len(chunks))
            return len(chunks)

        texts = [c.text for c in new_chunks]
        embeddings = self._embedder.embed_batch(texts)
        ids = [c.chunk_id for c in new_chunks]
        metas = [c.metadata for c in new_chunks]

        self._store.upsert(collection, ids=ids, embeddings=embeddings, texts=texts, metadatas=metas)

        log.info(
            "ingestion_complete",
            path=str(path),
            total_chunks=len(chunks),
            upserted=len(new_chunks),
            collection=collection,
        )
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

    def _apply_change_detection(
        self,
        new_chunks: list[DocumentChunk],
        collection: str,
        source_id: str,
    ) -> list[DocumentChunk]:
        """
        Fix 6: Content-hash-based change detection and delete-before-reinsert.

        Algorithm:
        1. Query the vector store for all existing chunks from source_id.
        2. Build a map of existing chunk_id → content_hash.
        3. Delete any existing chunks whose ID no longer appears in the
           freshly-produced chunk list (document shrank or was restructured).
        4. Return only the chunks that are new or whose content has changed.
        Unchanged chunks (same ID + same hash) are skipped to avoid
        redundant embeddings.
        """
        col = self._store.collections.get(collection)
        if col is None:
            return new_chunks  # Collection not available yet — upsert everything

        try:
            existing = col.get(
                where={"source_path": source_id},
                include=["metadatas"],
            )
        except Exception:
            return new_chunks  # Safe fallback

        existing_ids: list[str] = existing.get("ids") or []
        existing_metas: list[dict] = existing.get("metadatas") or []

        # Map chunk_id → stored content_hash for existing chunks
        stored_hashes: dict[str, str] = {}
        for chunk_id, meta in zip(existing_ids, existing_metas):
            if meta and "content_hash" in meta:
                stored_hashes[chunk_id] = meta["content_hash"]

        # IDs present in the freshly-chunked document
        new_ids = {c.chunk_id for c in new_chunks}

        # Delete orphaned chunks (IDs that existed but are no longer produced)
        orphaned = [cid for cid in existing_ids if cid not in new_ids]
        if orphaned:
            col.delete(ids=orphaned)
            log.info("orphaned_chunks_deleted", source=source_id, count=len(orphaned))

        # Return only chunks that are new or changed
        changed = []
        for chunk in new_chunks:
            current_hash = chunk.metadata.get("content_hash", "")
            if chunk.chunk_id in stored_hashes and stored_hashes[chunk.chunk_id] == current_hash:
                continue  # Unchanged — skip embedding
            changed.append(chunk)

        log.debug(
            "change_detection_complete",
            source=source_id,
            total=len(new_chunks),
            changed=len(changed),
            orphaned=len(orphaned),
        )
        return changed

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
        """
        Route a chunk to the correct collection.

        Fix 7 (phase 2): routing is now per-section (using section_type from
        the chunk's metadata) rather than per-document (document_type).
        This unblocks card_milestones and redemption_paths, which were
        previously unreachable because milestone/redemption content lives
        inside profile.md (document_type=card_profile) rather than as
        standalone documents.

        section_type takes precedence; document_type is the fallback.
        """
        section_type = metadata.get("section_type")
        if section_type == "milestone":
            return "card_milestones"
        if section_type == "rewards" and metadata.get("content_layer") == "card_fact":
            # redemption content (transfer partners, award charts) routes to
            # redemption_paths; general earn-rates stay in card_facts.
            # We detect redemption by checking specific section keywords.
            section_label = str(
                metadata.get("subsection") or metadata.get("section") or ""
            ).lower()
            if any(kw in section_label for kw in ("redemption", "transfer partner", "award chart")):
                return "redemption_paths"

        doc_type = metadata.get("document_type", "card_profile")
        doc_type_mapping = {
            "card_profile": "card_facts",
            "base_rewards": "card_facts",
            "optimization": "card_facts",
            "reference": "card_facts",
            "policy_update": "card_updates",
            "milestone": "card_milestones",
            "limited_offer": "merchant_offers",
            "redemption": "redemption_paths",
        }
        return doc_type_mapping.get(doc_type, "card_facts")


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
