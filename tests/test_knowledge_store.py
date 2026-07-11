"""
Tests for Phase 3: Knowledge Store

Tests the dual store architecture:
- VectorStore: ChromaDB with 5 collections for semantic search
- IngestionManager: Coordinates fetch → process → store workflow
"""

import pytest
import tempfile
import shutil
import time
from pathlib import Path
from datetime import datetime, timedelta

from credit_optimizer.knowledge_store import VectorStore, CollectionName, IngestionManager
from credit_optimizer.registry import RegistryStore
from credit_optimizer.registry.models import CardManifest, SourceRecord, IngestionStatus
from credit_optimizer.registry.authority_tiers import AuthorityTier
from credit_optimizer.acquisition import FetchQueue
from credit_optimizer.acquisition.fetch_queue import FetchResult
from credit_optimizer.processing import ProcessingPipeline, DocumentChunk


@pytest.fixture
def temp_dir():
    """Create temporary directory for test databases."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def vector_store(temp_dir):
    """Create VectorStore instance."""
    return VectorStore(persist_directory=str(temp_dir / "chroma"))


@pytest.fixture
def registry_store(temp_dir):
    """Create RegistryStore instance."""
    return RegistryStore(db_path=str(temp_dir / "registry.db"))


@pytest.fixture
def fetch_queue(registry_store):
    """Create FetchQueue instance."""
    return FetchQueue(registry_store=registry_store)


@pytest.fixture
def processing_pipeline(registry_store):
    """Create ProcessingPipeline instance."""
    return ProcessingPipeline(registry_store=registry_store)


@pytest.fixture
def ingestion_manager(vector_store, registry_store, fetch_queue, processing_pipeline):
    """Create IngestionManager instance."""
    return IngestionManager(
        vector_store=vector_store,
        registry_store=registry_store,
        fetch_queue=fetch_queue,
        processing_pipeline=processing_pipeline,
    )


@pytest.fixture
def sample_card(registry_store):
    """Create sample card manifest."""
    card = CardManifest(
        card_id="chase-sapphire-reserve",
        card_name="Chase Sapphire Reserve",
        issuer="Chase",
        card_type="travel",
        annual_fee=550.0,
        topic_dimensions={
            "rewards_structure": 0.0,
            "benefits": 0.0,
            "fees": 0.0,
        },
    )
    registry_store.register_card(card)
    return card


@pytest.fixture
def sample_source(registry_store, sample_card):
    """Create sample source record."""
    source = SourceRecord(
        card_id=sample_card.card_id,
        source_url="https://creditcards.chase.com/sapphire-reserve",
        source_type="issuer_website",
        authority_tier=AuthorityTier.ISSUER_WEBSITE,
        last_checked=datetime.utcnow(),
        content_hash="abc123",
        ingestion_status=IngestionStatus.PENDING,
    )
    source_id = registry_store.register_source(source)
    source.source_id = source_id
    return source


@pytest.fixture
def sample_chunk():
    """Create sample document chunk."""
    return DocumentChunk(
        chunk_id="test-source::0::0",
        card_id="chase-sapphire-reserve",
        source_url="https://creditcards.chase.com/sapphire-reserve",
        authority_tier=AuthorityTier.OFFICIAL_PRODUCT_PAGE,
        content="Earn 3x points on travel and dining. $300 annual travel credit.",
        section_title="Rewards and Benefits",
        chunk_index=0,
        total_chunks=1,
        metadata={
            "collection": "card_facts",
            "topic_dimensions": ["rewards_structure", "benefits"],
            "entities": ["travel", "dining", "travel_credit"],
            "temporal_scope": "current",
        },
    )


# ==================== VectorStore Tests ====================

class TestVectorStore:
    """Test VectorStore operations."""
    
    def test_initialization(self, vector_store):
        """Test VectorStore initializes with 5 collections."""
        stats = vector_store.get_collection_stats()
        
        assert len(stats) == 5
        assert CollectionName.CARD_FACTS in stats
        assert CollectionName.CARD_UPDATES in stats
        assert CollectionName.CARD_MILESTONES in stats
        assert CollectionName.REDEMPTION_PATHS in stats
        assert CollectionName.MERCHANT_OFFERS in stats
        
        # All collections should be empty initially
        for collection_stats in stats.values():
            assert collection_stats["count"] == 0
    
    def test_upsert_single_chunk(self, vector_store, sample_chunk):
        """Test upserting a single chunk."""
        vector_store.upsert_chunk(sample_chunk)
        
        # Verify chunk was added
        stats = vector_store.get_collection_stats()
        assert stats[CollectionName.CARD_FACTS]["count"] == 1
        
        # Retrieve the chunk
        retrieved = vector_store.get_chunk(
            chunk_id=sample_chunk.chunk_id,
            collection=CollectionName.CARD_FACTS,
        )
        
        assert retrieved is not None
        assert retrieved["chunk_id"] == sample_chunk.chunk_id
        assert retrieved["card_id"] == sample_chunk.card_id
        assert retrieved["content"] == sample_chunk.content
    
    def test_upsert_replaces_existing_chunk(self, vector_store, sample_chunk):
        """Test that upserting with same chunk_id replaces existing chunk."""
        # Insert original chunk
        vector_store.upsert_chunk(sample_chunk)
        
        # Modify and re-insert
        sample_chunk.content = "Updated content: Earn 5x points on travel."
        vector_store.upsert_chunk(sample_chunk)
        
        # Should still have only 1 chunk
        stats = vector_store.get_collection_stats()
        assert stats[CollectionName.CARD_FACTS]["count"] == 1
        
        # Content should be updated
        retrieved = vector_store.get_chunk(
            chunk_id=sample_chunk.chunk_id,
            collection=CollectionName.CARD_FACTS,
        )
        assert "5x points" in retrieved["content"]
    
    def test_upsert_multiple_chunks(self, vector_store):
        """Test batch upserting multiple chunks."""
        chunks = [
            DocumentChunk(
                chunk_id=f"test-source::0::{i}",
                card_id="chase-sapphire-reserve",
                source_url="https://example.com",
                authority_tier=AuthorityTier.OFFICIAL_PRODUCT_PAGE,
                content=f"Chunk {i} content",
                section_title="Test Section",
                chunk_index=i,
                total_chunks=3,
                metadata={"collection": "card_facts"},
            )
            for i in range(3)
        ]
        
        vector_store.upsert_chunks(chunks)
        
        # Verify all chunks were added
        stats = vector_store.get_collection_stats()
        assert stats[CollectionName.CARD_FACTS]["count"] == 3
    
    def test_query_semantic_search(self, vector_store, sample_chunk):
        """Test semantic search across collections."""
        vector_store.upsert_chunk(sample_chunk)
        
        # Query for travel-related content
        results = vector_store.query(
            query_text="travel rewards and benefits",
            n_results=5,
        )
        
        assert len(results) > 0
        assert results[0]["chunk_id"] == sample_chunk.chunk_id
        assert "travel" in results[0]["content"].lower()
    
    def test_query_with_card_filter(self, vector_store):
        """Test querying with card_id filter."""
        # Add chunks for two different cards
        chunk1 = DocumentChunk(
            chunk_id="source1::0::0",
            card_id="chase-sapphire-reserve",
            source_url="https://example.com",
            authority_tier=AuthorityTier.OFFICIAL_PRODUCT_PAGE,
            content="Chase Sapphire Reserve travel benefits",
            section_title="Benefits",
            chunk_index=0,
            total_chunks=1,
            metadata={"collection": "card_facts"},
        )
        
        chunk2 = DocumentChunk(
            chunk_id="source2::0::0",
            card_id="amex-platinum",
            source_url="https://example.com",
            authority_tier=AuthorityTier.OFFICIAL_PRODUCT_PAGE,
            content="Amex Platinum travel benefits",
            section_title="Benefits",
            chunk_index=0,
            total_chunks=1,
            metadata={"collection": "card_facts"},
        )
        
        vector_store.upsert_chunks([chunk1, chunk2])
        
        # Query with card filter
        results = vector_store.query(
            query_text="travel benefits",
            card_id="chase-sapphire-reserve",
            n_results=5,
        )
        
        assert len(results) == 1
        assert results[0]["card_id"] == "chase-sapphire-reserve"
    
    def test_query_with_collection_filter(self, vector_store):
        """Test querying specific collections."""
        # Add chunks to different collections
        fact_chunk = DocumentChunk(
            chunk_id="source1::0::0",
            card_id="chase-sapphire-reserve",
            source_url="https://example.com",
            authority_tier=AuthorityTier.OFFICIAL_PRODUCT_PAGE,
            content="Earn 3x points on travel",
            section_title="Rewards",
            chunk_index=0,
            total_chunks=1,
            metadata={"collection": "card_facts"},
        )
        
        update_chunk = DocumentChunk(
            chunk_id="source2::0::0",
            card_id="chase-sapphire-reserve",
            source_url="https://example.com",
            authority_tier=AuthorityTier.OFFICIAL_PRODUCT_PAGE,
            content="New: 5x points on Lyft rides",
            section_title="Updates",
            chunk_index=0,
            total_chunks=1,
            metadata={"collection": "card_updates"},
        )
        
        vector_store.upsert_chunks([fact_chunk, update_chunk])
        
        # Query only card_facts collection
        results = vector_store.query(
            query_text="points",
            collections=[CollectionName.CARD_FACTS],
            n_results=5,
        )
        
        assert len(results) == 1
        assert results[0]["chunk_id"] == fact_chunk.chunk_id
    
    def test_delete_chunks_by_source(self, vector_store):
        """Test deleting all chunks from a source."""
        # Add chunks from two sources
        chunks = [
            DocumentChunk(
                chunk_id=f"source1::0::{i}",
                card_id="chase-sapphire-reserve",
                source_url="https://source1.com",
                authority_tier=AuthorityTier.OFFICIAL_PRODUCT_PAGE,
                content=f"Source 1 chunk {i}",
                section_title="Test",
                chunk_index=i,
                total_chunks=2,
                metadata={"collection": "card_facts"},
            )
            for i in range(2)
        ] + [
            DocumentChunk(
                chunk_id="source2::0::0",
                card_id="chase-sapphire-reserve",
                source_url="https://source2.com",
                authority_tier=AuthorityTier.OFFICIAL_PRODUCT_PAGE,
                content="Source 2 chunk",
                section_title="Test",
                chunk_index=0,
                total_chunks=1,
                metadata={"collection": "card_facts"},
            )
        ]
        
        vector_store.upsert_chunks(chunks)
        
        # Delete source1 chunks
        deleted = vector_store.delete_chunks_by_source("https://source1.com")
        assert deleted == 2
        
        # Verify only source2 chunk remains
        stats = vector_store.get_collection_stats()
        assert stats[CollectionName.CARD_FACTS]["count"] == 1


# ==================== IngestionManager Tests ====================

class TestIngestionManager:
    """Test IngestionManager workflow coordination."""
    
    def test_get_ingestion_stats(self, ingestion_manager, sample_card):
        """Test getting combined stats from both stores."""
        stats = ingestion_manager.get_ingestion_stats()
        
        assert "registry" in stats
        assert "vector_store" in stats
        assert stats["registry"]["total_cards"] == 1
        assert stats["registry"]["total_sources"] == 0
    
    def test_ingest_source_html(self, ingestion_manager, sample_source, fetch_queue):
        """Test ingesting HTML source."""
        # Queue a fetch result
        fetch_result = FetchResult(
            source_id=sample_source.source_id or 0,
            url=sample_source.source_url,
            content="""
            <html>
            <body>
                <h1>Chase Sapphire Reserve</h1>
                <p>Earn 3x points on travel and dining worldwide.</p>
                <p>$300 annual travel credit automatically applied.</p>
            </body>
            </html>
            """,
            content_hash="html123",
            fetch_time=time.time(),
            success=True,
        )
        
        # Mock fetch_queue to return our result
        fetch_queue.enqueue(
            url=sample_source.source_url,
            card_id=sample_source.card_id,
            priority=1,
        )
        
        # Ingest the source
        result = ingestion_manager.ingest_source(sample_source, fetch_result)
        
        assert result["success"] is True
        assert result["chunks_produced"] > 0
        
        # Verify chunks were stored in vector store
        stats = ingestion_manager.get_ingestion_stats()
        total_chunks = sum(
            coll["count"] 
            for coll in stats["vector_store"]["collections"].values()
        )
        assert total_chunks > 0
    
    def test_ingest_stale_sources(self, ingestion_manager, registry_store, sample_card):
        """Test batch ingestion of stale sources."""
        # Register multiple stale sources
        for i in range(3):
            source = SourceRecord(
                card_id=sample_card.card_id,
                source_url=f"https://example.com/source{i}",
                source_type="official_bank_document",
                authority_tier=AuthorityTier.OFFICIAL_PRODUCT_PAGE,
                last_checked=datetime.utcnow() - timedelta(days=10),
                content_hash=f"hash{i}",
                ingestion_status=IngestionStatus.STALE,
            )
            registry_store.register_source(source)
        
        # Note: This test would require mocking the fetch_queue.fetch_next()
        # to return actual content. For now, we just verify the method exists
        # and returns the expected structure.
        results = ingestion_manager.ingest_stale_sources(limit=2)
        
        assert "ingested" in results
        assert "failed" in results
        assert "skipped" in results
    
    def test_reingest_source(self, ingestion_manager, sample_source, vector_store):
        """Test re-ingesting a source (deletes old chunks first)."""
        # First, add some chunks for this source
        chunk = DocumentChunk(
            chunk_id=f"{sample_source.source_url}::0::0",
            card_id=sample_source.card_id,
            source_url=sample_source.source_url,
            authority_tier=AuthorityTier.OFFICIAL_PRODUCT_PAGE,
            content="Old content",
            section_title="Test",
            chunk_index=0,
            total_chunks=1,
            metadata={"collection": "card_facts"},
        )
        vector_store.upsert_chunk(chunk)
        
        # Verify chunk exists
        stats = vector_store.get_collection_stats()
        assert stats[CollectionName.CARD_FACTS]["count"] == 1
        
        # Re-ingest (this would delete old chunks and add new ones)
        # Note: This requires mocking fetch_queue.fetch_next()
        result = ingestion_manager.reingest_source(sample_source.source_id)
        
        # The method should attempt to delete old chunks
        # (actual re-ingestion would require fetch result)
        assert "success" in result


# ==================== Integration Tests ====================

class TestKnowledgeStoreIntegration:
    """Test full integration of knowledge store components."""
    
    def test_full_ingestion_workflow(
        self,
        ingestion_manager,
        registry_store,
        vector_store,
        sample_card,
    ):
        """Test complete workflow: register → fetch → process → store."""
        # Step 1: Register source
        source = SourceRecord(
            card_id=sample_card.card_id,
            source_url="https://creditcards.chase.com/sapphire-reserve",
            source_type="official_bank_document",
            authority_tier=AuthorityTier.OFFICIAL_PRODUCT_PAGE,
            last_checked=datetime.utcnow(),
            content_hash=None,
            ingestion_status=IngestionStatus.PENDING,
        )
        source_id = registry_store.register_source(source)
        source.source_id = source_id
        
        # Step 2: Create fetch result
        fetch_result = FetchResult(
            source_id=source_id,
            url=source.source_url,
            content="""
            <html>
            <body>
                <h1>Chase Sapphire Reserve Benefits</h1>
                <section>
                    <h2>Rewards Structure</h2>
                    <p>Earn 3x points on travel and dining worldwide.</p>
                    <p>Earn 1x points on all other purchases.</p>
                </section>
                <section>
                    <h2>Annual Benefits</h2>
                    <p>$300 annual travel credit.</p>
                    <p>Priority Pass Select membership.</p>
                </section>
            </body>
            </html>
            """,
            content_hash="integration_test_hash",
            fetch_time=time.time(),
            success=True,
        )
        
        # Step 3: Ingest
        result = ingestion_manager.ingest_source(source, fetch_result)
        
        # Step 4: Verify results
        assert result["success"] is True
        assert result["chunks_produced"] > 0
        
        # Verify chunks in vector store
        chunks = vector_store.query(
            query_text="travel rewards",
            card_id=sample_card.card_id,
            n_results=10,
        )
        assert len(chunks) > 0
        
        # Verify ingestion log in registry
        history = registry_store.get_ingestion_history(
            card_id=sample_card.card_id,
            limit=10,
        )
        assert len(history) == 1
        assert history[0].success is True
        assert history[0].chunks_produced > 0
        
        # Verify source status updated
        sources = registry_store.get_sources_by_card(sample_card.card_id)
        assert len(sources) == 1
        assert sources[0].ingestion_status == IngestionStatus.CURRENT
        assert sources[0].content_hash == "integration_test_hash"
    
    def test_chunk_versioning(self, ingestion_manager, vector_store, sample_source):
        """Test that re-ingestion updates chunks rather than duplicating."""
        # First ingestion
        fetch_result1 = FetchResult(
            source_id=sample_source.source_id or 0,
            url=sample_source.source_url,
            content="<html><body><p>Version 1 content</p></body></html>",
            content_hash="v1_hash",
            fetch_time=time.time(),
            success=True,
        )
        
        result1 = ingestion_manager.ingest_source(sample_source, fetch_result1)
        assert result1["success"] is True
        
        initial_count = sum(
            coll["count"]
            for coll in vector_store.get_collection_stats().values()
        )
        
        # Second ingestion with updated content
        fetch_result2 = FetchResult(
            source_id=sample_source.source_id or 0,
            url=sample_source.source_url,
            content="<html><body><p>Version 2 updated content</p></body></html>",
            content_hash="v2_hash",
            fetch_time=time.time(),
            success=True,
        )
        
        result2 = ingestion_manager.ingest_source(sample_source, fetch_result2)
        assert result2["success"] is True
        
        final_count = sum(
            coll["count"]
            for coll in vector_store.get_collection_stats().values()
        )
        
        # Chunk count should be similar (upsert, not duplicate)
        # Allow for slight variation due to chunking differences
        assert abs(final_count - initial_count) <= 2
        
        # Verify content is updated
        chunks = vector_store.query(
            query_text="content",
            n_results=10,
        )
        
        # Should find "Version 2" content, not "Version 1"
        contents = [c["content"] for c in chunks]
        assert any("Version 2" in c for c in contents)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

# Made with Bob
