"""
Vector Store Implementation

ChromaDB-based vector store with 5 collections for different knowledge types.
Handles chunk storage, retrieval, and versioning.
"""

from enum import Enum
from typing import List, Dict, Any, Optional
from pathlib import Path
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import structlog
from .local_embeddings import HashEmbeddingModel

logger = structlog.get_logger(__name__)


class CollectionName(str, Enum):
    """Names of the 5 ChromaDB collections."""
    CARD_FACTS = "card_facts"
    CARD_UPDATES = "card_updates"
    CARD_MILESTONES = "card_milestones"
    REDEMPTION_PATHS = "redemption_paths"
    MERCHANT_OFFERS = "merchant_offers"


class VectorStore:
    """
    ChromaDB-based vector store with 5 specialized collections.
    
    Each collection stores a different type of credit card knowledge.
    """
    
    def __init__(
        self,
        persist_directory: str = "./chroma_store",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        """
        Initialize vector store.
        
        Args:
            persist_directory: Directory to persist ChromaDB data
            embedding_model: Sentence transformer model name
        """
        self.persist_directory = persist_directory
        Path(persist_directory).mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True,
            )
        )
        
        # Initialize embedding model. In first-run/offline environments the
        # configured model may not be cached yet, so use a deterministic local
        # fallback instead of failing during CLI startup.
        try:
            self.embedding_model = SentenceTransformer(embedding_model)
            embedding_backend = "sentence_transformer"
        except Exception as exc:
            self.embedding_model = HashEmbeddingModel()
            embedding_backend = "hash_fallback"
            logger.warning(
                "embedding_model_fallback",
                model=embedding_model,
                error=str(exc),
            )
        logger.info(
            "embedding_model_loaded",
            model=embedding_model,
            backend=embedding_backend,
            dimensions=self.embedding_model.get_sentence_embedding_dimension(),
        )
        
        # Initialize collections
        self.collections = {}
        for collection_name in CollectionName:
            self.collections[collection_name.value] = self._get_or_create_collection(
                collection_name.value
            )
        
        logger.info(
            "vector_store_initialized",
            persist_directory=persist_directory,
            collections=list(self.collections.keys()),
        )
    
    def _get_or_create_collection(self, name: str):
        """
        Get or create a ChromaDB collection.
        
        Args:
            name: Collection name
            
        Returns:
            ChromaDB collection object
        """
        try:
            collection = self.client.get_collection(name=name)
            logger.debug("collection_loaded", name=name, count=collection.count())
        except Exception:
            collection = self.client.create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},  # Use cosine similarity
            )
            logger.info("collection_created", name=name)
        
        return collection
    
    def upsert(
        self,
        collection: str,
        ids: List[str],
        embeddings: List[List[float]],
        texts: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> None:
        """
        Upsert documents into a collection.
        
        Args:
            collection: Collection name
            ids: Document IDs
            embeddings: Document embeddings
            texts: Document texts
            metadatas: Document metadata dicts
        """
        col = self.collections.get(collection)
        if not col:
            logger.error("invalid_collection", collection_name=collection)
            return
        
        col.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        
        logger.debug(
            "documents_upserted",
            collection=collection,
            count=len(ids),
        )
    
    def query(
        self,
        collection: str,
        query_embedding: List[float],
        top_k: int = 8,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Query a collection for similar documents.
        
        Args:
            collection: Collection name
            query_embedding: Query embedding vector
            top_k: Number of results to return
            where: Metadata filter conditions
            
        Returns:
            List of result dicts with id, text, metadata, distance
        """
        col = self.collections.get(collection)
        if not col:
            logger.error("invalid_collection", collection_name=collection)
            return []
        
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
                "similarity": 1 - results["distances"][0][i],
            })
        return chunks
    
    def query_text(
        self,
        query_text: str,
        collection_names: Optional[List[str]] = None,
        n_results: int = 10,
        where: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Query collections using text (auto-generates embedding).
        
        Args:
            query_text: Query text to search for
            collection_names: List of collection names to search (None = all)
            n_results: Number of results per collection
            where: Metadata filter conditions
            
        Returns:
            Dict mapping collection name to list of results
        """
        if collection_names is None:
            collection_names = list(self.collections.keys())
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode(query_text).tolist()
        
        results = {}
        for collection_name in collection_names:
            collection_results = self.query(
                collection=collection_name,
                query_embedding=query_embedding,
                top_k=n_results,
                where=where,
            )
            results[collection_name] = collection_results
            logger.debug(
                "collection_queried",
                collection=collection_name,
                results=len(collection_results),
            )
        
        return results
    
    def get_all_card_ids(self) -> List[str]:
        """
        Get all unique card IDs from the card_facts collection.
        
        Returns:
            List of unique card IDs
        """
        col = self.collections.get("card_facts")
        if not col:
            return []
        
        all_meta = col.get(include=["metadatas"])["metadatas"]
        return list({m.get("card_id") for m in all_meta if m.get("card_id")})
    
    def get_chunk(self, chunk_id: str, collection_name: str) -> Optional[Dict[str, Any]]:
        """
        Get a specific chunk by ID.
        
        Args:
            chunk_id: Chunk identifier
            collection_name: Collection name
            
        Returns:
            Chunk data dict or None if not found
        """
        collection = self.collections.get(collection_name)
        if not collection:
            return None
        
        result = collection.get(
            ids=[chunk_id],
            include=["documents", "metadatas"],
        )
        
        if result["ids"] and len(result["ids"]) > 0:
            return {
                "chunk_id": result["ids"][0],
                "text": result["documents"][0],
                "metadata": result["metadatas"][0],
            }
        
        return None
    
    def delete_chunks_by_source(self, source_url: str) -> Dict[str, int]:
        """
        Delete all chunks from a specific source URL.
        
        Useful when a source is deprecated or needs complete re-ingestion.
        
        Args:
            source_url: Source URL to delete chunks from
            
        Returns:
            Dict mapping collection name to number of chunks deleted
        """
        counts = {}
        
        for collection_name, collection in self.collections.items():
            # Query for chunks from this source
            result = collection.get(
                where={"source_url": source_url},
                include=["documents"],
            )
            
            if result["ids"] and len(result["ids"]) > 0:
                # Delete the chunks
                collection.delete(ids=result["ids"])
                counts[collection_name] = len(result["ids"])
                logger.info(
                    "chunks_deleted",
                    collection=collection_name,
                    source_url=source_url,
                    count=len(result["ids"]),
                )
        
        return counts
    
    def get_collection_stats(self) -> Dict[str, Dict[str, Any]]:
        """
        Get statistics for all collections.
        
        Returns:
            Dict mapping collection name to stats dict
        """
        stats = {}
        for collection_name, collection in self.collections.items():
            stats[collection_name] = {
                "count": collection.count(),
                "name": collection_name,
            }
        
        return stats
    
    def reset(self) -> None:
        """
        Reset all collections (delete all data).
        
        WARNING: This is destructive and cannot be undone.
        """
        logger.warning("resetting_vector_store")
        
        for collection_name in self.collections.keys():
            self.client.delete_collection(name=collection_name)
        
        # Recreate collections
        self.collections = {}
        for collection_name in CollectionName:
            self.collections[collection_name.value] = self._get_or_create_collection(
                collection_name.value
            )
        
        logger.info("vector_store_reset_complete")

# Made with Bob
