"""
Retrieval Engine Data Models

Defines structures for retrieval queries and results.
"""

from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

from ..vector_store import CollectionName


class RetrievalQuery(BaseModel):
    """
    Query specification for retrieval engine.
    
    Combines semantic search with structured metadata filtering.
    """
    
    # Semantic query
    query_text: str = Field(
        ...,
        description="Natural language query for semantic search"
    )
    
    # Collection targeting
    collections: Optional[List[CollectionName]] = Field(
        default=None,
        description="Collections to search (None = all collections)"
    )
    
    # Metadata filters
    card_ids: Optional[List[str]] = Field(
        default=None,
        description="Filter to specific card IDs"
    )
    issuer: Optional[str] = Field(
        default=None,
        description="Filter to specific issuer"
    )
    co_brand_partner: Optional[str] = Field(
        default=None,
        description="Filter to specific co-brand partner"
    )
    card_family: Optional[str] = Field(
        default=None,
        description="Filter to specific card family"
    )
    topic_primary: Optional[str] = Field(
        default=None,
        description="Filter to specific primary topic"
    )
    spend_categories: Optional[List[str]] = Field(
        default=None,
        description="Filter to chunks covering these spend categories"
    )
    benefit_category: Optional[str] = Field(
        default=None,
        description="Filter to specific benefit category"
    )
    max_authority_tier: Optional[int] = Field(
        default=None,
        ge=1,
        le=6,
        description="Maximum authority tier (1=highest, 6=lowest)"
    )
    include_expired: bool = Field(
        default=False,
        description="Include chunks with expiry_date in the past"
    )
    
    # Retrieval parameters
    top_k: int = Field(
        default=15,
        ge=1,
        le=50,
        description="Number of chunks to retrieve per collection"
    )
    min_similarity: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum cosine similarity threshold"
    )
    
    # Ranking weights
    semantic_weight: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Weight for semantic similarity in composite score"
    )
    authority_weight: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Weight for authority tier in composite score"
    )
    recency_weight: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Weight for recency in composite score"
    )


class RetrievedChunk(BaseModel):
    """
    A single retrieved chunk with scoring metadata.
    """
    
    # Chunk identification
    chunk_id: str = Field(..., description="Unique chunk identifier")
    collection: CollectionName = Field(..., description="Source collection")
    
    # Content
    content: str = Field(..., description="Chunk text content")
    
    # Metadata (flattened from chunk metadata)
    card_id: str
    card_name: str
    issuer: str
    source_url: str
    authority_tier: int
    topic_primary: str  # legacy field — mirrors section_type for back-compat
    section_type: str = Field(
        default="",
        description="Controlled section vocabulary: fees|rewards|lounge|travel|milestone|eligibility|insurance|pros|cons|competitors|mitc"
    )
    content_layer: str = Field(
        default="card_fact",
        description="card_fact|card_update|reference|offer|strategy"
    )
    effective_date: str
    last_verified: str
    
    # Additional metadata
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Full chunk metadata"
    )
    
    # Scoring
    semantic_similarity: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Cosine similarity score"
    )
    authority_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Authority-based score (1/tier normalized)"
    )
    recency_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Recency-based score"
    )
    composite_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Final composite ranking score"
    )
    
    # Conflict/supersession flag (set by resolve_conflicts)
    is_superseded: bool = Field(
        default=False,
        description="True when a newer card_update chunk overrides this chunk's facts"
    )


class ConflictInfo(BaseModel):
    """
    Information about a detected conflict between sources.
    """
    
    card_id: str = Field(..., description="Card with conflicting information")
    topic: str = Field(..., description="Topic dimension with conflict")
    
    primary_chunk_id: str = Field(
        ...,
        description="Higher authority chunk (kept in primary results)"
    )
    primary_authority: int = Field(..., description="Authority tier of primary")
    
    conflicting_chunk_id: str = Field(
        ...,
        description="Lower authority chunk (moved to context)"
    )
    conflicting_authority: int = Field(..., description="Authority tier of conflict")
    
    description: str = Field(
        ...,
        description="Human-readable conflict description"
    )


class RetrievalResult(BaseModel):
    """
    Complete result of a retrieval operation.
    
    Includes primary chunks, context chunks, conflict detection,
    and completeness scoring.
    """
    
    # Query metadata
    query: RetrievalQuery = Field(..., description="Original query")
    retrieved_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="When retrieval was performed"
    )
    
    # Primary results
    primary_chunks: List[RetrievedChunk] = Field(
        default_factory=list,
        description="Authoritative, deduplicated chunks for fact extraction"
    )
    
    # Context results
    context_chunks: List[RetrievedChunk] = Field(
        default_factory=list,
        description="Lower-authority chunks for reference and conflict surfacing"
    )
    
    # Conflict detection
    conflicts: List[ConflictInfo] = Field(
        default_factory=list,
        description="Detected conflicts between sources"
    )
    has_conflicts: bool = Field(
        default=False,
        description="Whether any conflicts were detected"
    )
    
    # Completeness scoring
    completeness_score: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Percentage of expected topic dimensions covered"
    )
    missing_dimensions: List[str] = Field(
        default_factory=list,
        description="Topic dimensions with no coverage"
    )
    has_knowledge_gaps: bool = Field(
        default=False,
        description="Whether completeness is below 70%"
    )
    
    # Data freshness
    oldest_verification: Optional[str] = Field(
        default=None,
        description="Oldest last_verified date among primary chunks (ISO format)"
    )
    data_freshness_days: Optional[int] = Field(
        default=None,
        description="Days since oldest verification"
    )
    
    # Statistics
    total_retrieved: int = Field(
        default=0,
        description="Total chunks retrieved before filtering"
    )
    total_filtered: int = Field(
        default=0,
        description="Chunks filtered out by similarity threshold"
    )
    
    def as_context_string(self) -> str:
        """
        Format retrieval result as a context string for LLM consumption.
        
        Returns:
            Formatted string with all primary and context chunks
        """
        lines = []
        
        # Add primary chunks
        if self.primary_chunks:
            lines.append("=== PRIMARY CHUNKS ===\n")
            for i, chunk in enumerate(self.primary_chunks, 1):
                lines.append(f"[Chunk {i}] {chunk.card_name} ({chunk.collection.value})")
                lines.append(f"Authority: Tier {chunk.authority_tier} | Similarity: {chunk.semantic_similarity:.2f}")
                lines.append(f"Content: {chunk.content}")
                lines.append("")
        
        # Add context chunks if any
        if self.context_chunks:
            lines.append("\n=== CONTEXT CHUNKS ===\n")
            for i, chunk in enumerate(self.context_chunks, 1):
                lines.append(f"[Context {i}] {chunk.card_name} ({chunk.collection.value})")
                lines.append(f"Authority: Tier {chunk.authority_tier} | Similarity: {chunk.semantic_similarity:.2f}")
                lines.append(f"Content: {chunk.content}")
                lines.append("")
        
        # Add metadata
        lines.append(f"\n=== METADATA ===")
        lines.append(f"Completeness: {self.completeness_score}%")
        lines.append(f"Has gaps: {self.has_knowledge_gaps}")
        lines.append(f"Conflicts: {len(self.conflicts)}")
        
        return "\n".join(lines)
    
    total_deduplicated: int = Field(
        default=0,
        description="Duplicate chunks removed"
    )


# Made with Bob