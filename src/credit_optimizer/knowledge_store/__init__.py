"""Backward-compatible in-memory knowledge store facade."""

from __future__ import annotations

import math
import re
from typing import Iterable

from credit_optimizer.processing import DocumentChunk, ProcessingPipeline
from credit_optimizer.registry.models import IngestionLogEntry, IngestionStatus
from credit_optimizer.vector_store.vector_store import CollectionName


class VectorStore:
    def __init__(self, persist_directory: str = "./chroma_store", embedding_model: str = "hash"):
        self.persist_directory = persist_directory
        self.collections: dict[str, dict[str, dict]] = {name.value: {} for name in CollectionName}

    def upsert_chunk(self, chunk: DocumentChunk) -> None:
        self.upsert_chunks([chunk])

    def upsert_chunks(self, chunks: Iterable[DocumentChunk]) -> None:
        for chunk in chunks:
            collection = str(chunk.metadata.get("collection", CollectionName.CARD_FACTS.value))
            self.collections.setdefault(collection, {})[chunk.chunk_id] = {
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "card_id": chunk.card_id,
                "source_url": chunk.source_url,
                "metadata": {
                    **chunk.metadata,
                    "card_id": chunk.card_id,
                    "source_url": chunk.source_url,
                    "authority_tier": int(chunk.authority_tier),
                    "section_title": chunk.section_title,
                    "chunk_index": chunk.chunk_index,
                    "total_chunks": chunk.total_chunks,
                },
            }

    def query(
        self,
        query_text: str,
        card_id: str | None = None,
        collections: list[CollectionName | str] | None = None,
        n_results: int = 10,
        **_: object,
    ) -> list[dict]:
        collection_names = [
            collection.value if hasattr(collection, "value") else str(collection)
            for collection in collections
        ] if collections else list(self.collections.keys())

        results = []
        query_tokens = self._tokens(query_text)
        for collection in collection_names:
            for chunk in self.collections.get(collection, {}).values():
                if card_id and chunk["card_id"] != card_id:
                    continue
                score = self._score(query_tokens, self._tokens(chunk["content"]))
                results.append({**chunk, "distance": 1.0 - score})

        results.sort(key=lambda item: item["distance"])
        return results[:n_results]

    def get_chunk(self, chunk_id: str, collection: CollectionName | str = CollectionName.CARD_FACTS, **_: object):
        collection_name = collection.value if hasattr(collection, "value") else str(collection)
        return self.collections.get(collection_name, {}).get(chunk_id)

    def delete_chunks_by_source(self, source_url: str) -> int:
        deleted = 0
        for collection in self.collections.values():
            ids = [
                chunk_id
                for chunk_id, chunk in collection.items()
                if chunk["source_url"] == source_url
            ]
            for chunk_id in ids:
                del collection[chunk_id]
                deleted += 1
        return deleted

    def get_collection_stats(self) -> dict[str, dict]:
        return {
            name: {"count": len(chunks), "name": name}
            for name, chunks in self.collections.items()
        }

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    @staticmethod
    def _score(query_tokens: set[str], content_tokens: set[str]) -> float:
        if not query_tokens or not content_tokens:
            return 0.0
        return len(query_tokens & content_tokens) / math.sqrt(len(query_tokens) * len(content_tokens))


class IngestionManager:
    def __init__(self, vector_store, registry_store, fetch_queue=None, processing_pipeline=None):
        self.vector_store = vector_store
        self.registry_store = registry_store
        self.fetch_queue = fetch_queue
        self.processing_pipeline = processing_pipeline or ProcessingPipeline(registry_store)

    def get_ingestion_stats(self) -> dict:
        cards = self.registry_store.get_all_cards(active_only=False)
        return {
            "registry": {
                "total_cards": len(cards),
                "total_sources": sum(len(self.registry_store.get_sources_by_card(card.card_id)) for card in cards),
            },
            "vector_store": {"collections": self.vector_store.get_collection_stats()},
        }

    def ingest_source(self, source, fetch_result) -> dict:
        if not fetch_result.success:
            return {"success": False, "chunks_produced": 0}
        self.vector_store.delete_chunks_by_source(source.source_url)
        chunks = self.processing_pipeline.process(source, fetch_result)
        self.vector_store.upsert_chunks(chunks)
        if source.source_id:
            self.registry_store.update_source_check(
                source.source_id,
                fetch_result.content_hash or source.content_hash or "",
                IngestionStatus.CURRENT,
            )
            self.registry_store.log_ingestion(
                IngestionLogEntry(
                    source_id=source.source_id,
                    card_id=source.card_id,
                    source_url=source.source_url,
                    success=True,
                    chunks_produced=len(chunks),
                )
            )
        return {"success": True, "chunks_produced": len(chunks)}

    def ingest_stale_sources(self, limit: int = 10) -> dict:
        return {"ingested": 0, "failed": 0, "skipped": len(self.registry_store.get_stale_sources()[:limit])}

    def reingest_source(self, source_id: int | None) -> dict:
        return {"success": source_id is not None}


__all__ = ["VectorStore", "CollectionName", "IngestionManager"]
