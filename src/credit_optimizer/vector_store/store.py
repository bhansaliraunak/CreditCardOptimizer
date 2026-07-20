"""
ChromaDB Wrapper.

Provides upsert, query, and delete operations.
All collections are created on first access.

Key design: metadata filtering is critical.
Query should return chunks for specific card_id and recent effective_date,
not a random mix of outdated and current facts.
"""

import chromadb
from chromadb.config import Settings as ChromaSettings
from ..config import settings as app_settings
from .collections import COLLECTIONS


class VectorStore:

    def __init__(self):
        self._client = chromadb.PersistentClient(
            path=app_settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._ensure_collections()

    def _ensure_collections(self):
        for name in COLLECTIONS:
            self._client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},
            )

    def upsert(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        texts: list[str],
        metadatas: list[dict],
    ):
        col = self._client.get_collection(collection)
        col.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)

    def query(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 8,
        where: dict | None = None,   # Metadata filter
    ) -> list[dict]:
        """
        Returns top-k chunks as list of:
        {id, text, metadata, distance}
        """
        col = self._client.get_collection(collection)
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = col.query(**kwargs)
        chunks = []
        for i in range(len(results["ids"][0])):
            chunks.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            })
        return chunks

    def get_all_card_ids(self) -> list[str]:
        """Returns unique card_ids across all fact chunks."""
        col = self._client.get_collection("card_facts")
        all_meta = col.get(include=["metadatas"])["metadatas"]
        return list({m.get("card_id") for m in all_meta if m.get("card_id")})

    def get_source_content_hash(self, where: dict) -> str | None:
        """
        Return the stored ``content_hash`` for the first chunk matching ``where``,
        searched across every collection. Used for content-based change
        detection on re-ingest. Returns ``None`` if the source is not present.
        """
        for name in COLLECTIONS:
            col = self._client.get_collection(name)
            res = col.get(where=where, include=["metadatas"], limit=1)
            metas = res.get("metadatas") or []
            if metas:
                return metas[0].get("content_hash")
        return None

    def delete_by_source(self, where: dict) -> int:
        """
        Delete every chunk matching ``where`` across all collections.

        A source's sections may route to several collections (e.g. a profile's
        milestone section lands in ``card_milestones``), so all collections are
        scanned. Deleting before re-insert prevents stale/orphaned chunks when a
        re-ingested document drops or shrinks sections. Returns total deleted.
        """
        total = 0
        for name in COLLECTIONS:
            col = self._client.get_collection(name)
            res = col.get(where=where, include=[])
            ids = res.get("ids") or []
            if ids:
                col.delete(ids=ids)
                total += len(ids)
        return total

# Made with Bob
