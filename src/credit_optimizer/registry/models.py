"""
Registry Data Models

Pydantic models for card manifests and source records.
These represent the structured data stored in the registry SQLite database.
"""

from datetime import datetime
from typing import List, Optional
from enum import Enum
from pydantic import BaseModel, Field, HttpUrl

from .authority_tiers import AuthorityTier


class IngestionStatus(str, Enum):
    """Status of a source's ingestion."""
    PENDING = "pending"      # Registered but not yet ingested
    CURRENT = "current"      # Successfully ingested and up-to-date
    STALE = "stale"          # Content has changed, needs re-ingestion
    FAILED = "failed"        # Fetch or ingestion failed
    DEPRECATED = "deprecated" # Source no longer active


class CardNetwork(str, Enum):
    """Credit card network."""
    VISA = "visa"
    MASTERCARD = "mastercard"
    AMEX = "amex"
    RUPAY = "rupay"


class RewardCurrencyType(str, Enum):
    """Type of reward currency the card offers."""
    ISSUER_POINTS = "issuer_points"
    CO_BRAND_LOYALTY_POINTS = "co_brand_loyalty_points"
    CASHBACK = "cashback"


class CardManifest(BaseModel):
    """
    One record per card in the system.
    
    The card manifest is the authoritative record of what we know
    about a card and where that knowledge comes from.
    """
    
    # Identity
    card_id: str = Field(
        ...,
        description="Canonical slug identifier (e.g., 'hdfc-regalia-gold')"
    )
    card_name: str = Field(
        ...,
        description="Full human-readable name (e.g., 'HDFC Regalia Gold Credit Card')"
    )
    issuer: str = Field(
        ...,
        description="Bank name (e.g., 'HDFC Bank', 'Axis Bank')"
    )
    card_family: Optional[str] = Field(
        None,
        description="Named family if applicable (e.g., 'Regalia'), else None"
    )
    card_network: CardNetwork = Field(
        CardNetwork.VISA,
        description="Card network (Visa, Mastercard, Amex, RuPay)"
    )
    co_brand_partner: Optional[str] = Field(
        None,
        description="Partner name if co-brand (e.g., 'Marriott'), else None"
    )
    co_brand_loyalty_program: Optional[str] = Field(
        None,
        description="Loyalty program slug if co-brand (e.g., 'marriott_bonvoy'), else None"
    )
    reward_currency_type: RewardCurrencyType = Field(
        RewardCurrencyType.ISSUER_POINTS,
        description="Type of reward currency"
    )
    
    # Knowledge state
    source_urls: List[str] = Field(
        default_factory=list,
        description="List of all registered source URLs for this card"
    )
    completeness_score: float = Field(
        0.0,
        ge=0.0,
        le=100.0,
        description="Percentage of expected topic dimensions with coverage (0-100)"
    )
    covered_dimensions: List[str] = Field(
        default_factory=list,
        description="List of topic dimensions that have current coverage"
    )
    missing_dimensions: List[str] = Field(
        default_factory=list,
        description="List of expected topic dimensions without coverage"
    )
    overall_freshness_date: Optional[datetime] = Field(
        None,
        description="Oldest last-verified date across all active sources"
    )
    
    # Status
    active: bool = Field(
        True,
        description="Whether this card is currently being tracked"
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="When this card was registered"
    )
    updated_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="When this record was last updated"
    )
    
    class Config:
        use_enum_values = True


class SourceRecord(BaseModel):
    """
    One record per source URL per card.
    
    Tracks the state of each source: when it was last checked,
    when it last changed, its authority level, and ingestion status.
    """
    
    # Identity
    source_id: Optional[int] = Field(
        None,
        description="Auto-generated database ID"
    )
    card_id: str = Field(
        ...,
        description="Card this source belongs to"
    )
    source_url: str = Field(
        ...,
        description="URL of the source"
    )
    
    # Classification
    source_type: str = Field(
        ...,
        description="Type of source (official_bank_document, press_release, etc.)"
    )
    authority_tier: AuthorityTier = Field(
        ...,
        description="Authority tier (1-6, where 1 is highest)"
    )
    topic_coverage: List[str] = Field(
        default_factory=list,
        description="Topics this source covers (earn_rates, milestones, etc.)"
    )
    
    # Scheduling
    check_frequency_days: int = Field(
        7,
        description="How often this source should be re-fetched (in days)"
    )
    last_checked: Optional[datetime] = Field(
        None,
        description="When the system last fetched this URL"
    )
    last_changed: Optional[datetime] = Field(
        None,
        description="When the content hash last changed"
    )
    last_ingested: Optional[datetime] = Field(
        None,
        description="When chunks from this source were last written to vector store"
    )
    
    # Content tracking
    content_hash: Optional[str] = Field(
        None,
        description="SHA-256 hash of extracted text content from last fetch"
    )
    
    # Status
    ingestion_status: IngestionStatus = Field(
        IngestionStatus.PENDING,
        description="Current ingestion status"
    )
    failure_count: int = Field(
        0,
        description="Number of consecutive fetch failures"
    )
    last_error: Optional[str] = Field(
        None,
        description="Last error message if fetch/ingestion failed"
    )
    
    # Metadata
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="When this source was registered"
    )
    updated_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="When this record was last updated"
    )
    
    class Config:
        use_enum_values = True


class IngestionLogEntry(BaseModel):
    """
    One record per ingestion event.
    
    Tracks the history of ingestion operations for audit and debugging.
    """
    
    log_id: Optional[int] = Field(
        None,
        description="Auto-generated database ID"
    )
    source_id: int = Field(
        ...,
        description="Source that was ingested"
    )
    card_id: str = Field(
        ...,
        description="Card the source belongs to"
    )
    source_url: str = Field(
        ...,
        description="URL that was ingested"
    )
    
    # Ingestion results
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="When ingestion occurred"
    )
    success: bool = Field(
        ...,
        description="Whether ingestion succeeded"
    )
    chunks_produced: int = Field(
        0,
        description="Number of chunks created"
    )
    chunks_updated: int = Field(
        0,
        description="Number of existing chunks updated"
    )
    chunks_deprecated: int = Field(
        0,
        description="Number of chunks marked as deprecated"
    )
    
    # Error tracking
    error_message: Optional[str] = Field(
        None,
        description="Error message if ingestion failed"
    )
    
    class Config:
        use_enum_values = True


class CompletenessAssessment(BaseModel):
    """
    One record per (card, topic_dimension) pair.
    
    Tracks whether coverage exists for each expected topic dimension.
    """
    
    assessment_id: Optional[int] = Field(
        None,
        description="Auto-generated database ID"
    )
    card_id: str = Field(
        ...,
        description="Card being assessed"
    )
    topic_dimension: str = Field(
        ...,
        description="Topic dimension (earn_rates, milestones, etc.)"
    )
    
    # Coverage state
    has_coverage: bool = Field(
        False,
        description="Whether at least one current chunk exists for this dimension"
    )
    chunk_count: int = Field(
        0,
        description="Number of current chunks for this dimension"
    )
    last_confirmed: Optional[datetime] = Field(
        None,
        description="When coverage was last confirmed"
    )
    
    # Source tracking
    source_urls: List[str] = Field(
        default_factory=list,
        description="URLs of sources providing coverage"
    )
    highest_authority_tier: Optional[int] = Field(
        None,
        description="Highest authority tier among covering sources"
    )
    
    class Config:
        use_enum_values = True


class ConflictLogEntry(BaseModel):
    """
    One record per detected conflict between chunks.
    
    Tracks when sources disagree and how conflicts were resolved.
    """
    
    conflict_id: Optional[int] = Field(
        None,
        description="Auto-generated database ID"
    )
    card_id: str = Field(
        ...,
        description="Card with conflicting information"
    )
    topic: str = Field(
        ...,
        description="Topic where conflict occurred"
    )
    
    # Conflict details
    conflicting_chunk_ids: List[str] = Field(
        ...,
        description="IDs of chunks that conflict"
    )
    authority_tiers_involved: List[int] = Field(
        ...,
        description="Authority tiers of conflicting sources"
    )
    resolution_applied: str = Field(
        ...,
        description="How the conflict was resolved (e.g., 'higher_authority_wins')"
    )
    
    # Metadata
    detected_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="When conflict was detected"
    )
    resolved: bool = Field(
        False,
        description="Whether conflict has been resolved"
    )
    
    class Config:
        use_enum_values = True

# Made with Bob
