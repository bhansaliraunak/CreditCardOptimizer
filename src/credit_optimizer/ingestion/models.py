"""
Processing Pipeline Data Models

Defines DocumentChunk and ChunkMetadata structures.
"""

from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    """
    Complete metadata schema for a document chunk.
    
    20 required fields across 4 dimensions + 1 cross-cutting field.
    """
    
    # Dimension 1 — Identity (8 fields)
    card_id: str = Field(..., description="Canonical slug identifier for the card")
    card_name: str = Field(..., description="Full human-readable card name")
    issuer: str = Field(..., description="Bank name")
    card_family: str = Field(..., description="Named family if applicable, else 'none'")
    card_network: str = Field(..., description="visa, mastercard, amex, rupay")
    co_brand_partner: str = Field(..., description="Partner name if co-brand, else 'none'")
    co_brand_loyalty_program: str = Field(..., description="Program slug if co-brand, else 'none'")
    reward_currency_type: str = Field(..., description="issuer_points, co_brand_loyalty_points, cashback")
    
    # Dimension 2 — Topic (6 fields)
    document_type: str = Field(
        ...,
        description="base_policy, policy_update, limited_offer, press_release, loyalty_program_document, community_report"
    )
    topic_primary: str = Field(
        ...,
        description="earn_rates, redemption_paths, milestones, exclusions, fees, lounge_benefits, insurance_benefits, offers, eligibility, card_comparison"
    )
    topic_tags: str = Field(..., description="Comma-separated string of all relevant topic labels")
    spend_categories: str = Field(..., description="Comma-separated string of applicable spend categories")
    benefit_type: str = Field(
        ...,
        description="rewards, lifestyle, insurance, lounge, loyalty_program, cashback"
    )
    benefit_category: str = Field(
        ...,
        description="bonus_points, free_night_award, status_upgrade, voucher, fee_waiver, lounge_access, travel_insurance, none"
    )
    
    # Dimension 3 — Time (6 fields)
    effective_date: str = Field(..., description="ISO date when this information became accurate")
    expiry_date: str = Field(..., description="ISO date when this information stops being valid, 'none' if permanent")
    update_type: str = Field(
        ...,
        description="devaluation, enhancement, fee_change, new_benefit, program_change, none"
    )
    severity: str = Field(..., description="high, medium, low, none (for updates)")
    supersedes_doc: str = Field(..., description="Document name this replaces, 'none' if not a replacement")
    
    # Dimension 4 — Provenance (5 fields)
    source_type: str = Field(
        ...,
        description="official_bank_document, loyalty_program_document, press_release, established_journalism, community_report"
    )
    source_url: str = Field(..., description="Origin URL")
    authority_tier: int = Field(..., ge=1, le=6, description="Authority tier (1-6, where 1 is highest)")
    confidence: str = Field(..., description="verified, inferred, community_reported")
    last_verified: str = Field(..., description="ISO date when this source was last confirmed accurate")
    
    # Cross-cutting field
    query_intent: str = Field(
        ...,
        description="Comma-separated string of applicable query types: transaction_optimization, card_comparison, milestone_advice, acquisition, redemption, devaluation_impact"
    )


class DocumentChunk(BaseModel):
    """
    A single semantic unit of document content with complete metadata.
    
    This is the fundamental unit of knowledge in the system.
    """
    
    # Identity
    chunk_id: str = Field(
        ...,
        description="Stable identifier: source_url::section_index::chunk_index"
    )
    
    # Content
    text: str = Field(..., description="The actual text content of this chunk")
    token_count: int = Field(..., description="Number of tokens in the text")
    
    # Metadata
    metadata: ChunkMetadata = Field(..., description="Complete metadata for this chunk")
    
    # Processing info
    content_hash: str = Field(..., description="SHA-256 hash of the text content")
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="When this chunk was created"
    )
    
    # Collection assignment
    collection_name: str = Field(
        ...,
        description="Which ChromaDB collection this chunk belongs to: card_facts, card_updates, card_milestones, redemption_paths, merchant_offers"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "chunk_id": "https://example.com/card::0::1",
                "text": "Earn 5% cashback on all online spends up to ₹1,000 per month.",
                "token_count": 15,
                "metadata": {
                    "card_id": "hdfc-millennia",
                    "card_name": "HDFC Bank Millennia Credit Card",
                    "issuer": "HDFC Bank",
                    "card_family": "Millennia",
                    "card_network": "visa",
                    "co_brand_partner": "none",
                    "co_brand_loyalty_program": "none",
                    "reward_currency_type": "cashback",
                    "document_type": "base_policy",
                    "topic_primary": "earn_rates",
                    "topic_tags": "earn_rates,cashback,online_spends",
                    "spend_categories": "online",
                    "benefit_type": "cashback",
                    "benefit_category": "none",
                    "effective_date": "2024-01-01",
                    "expiry_date": "none",
                    "update_type": "none",
                    "severity": "none",
                    "supersedes_doc": "none",
                    "source_type": "official_bank_document",
                    "source_url": "https://example.com/card",
                    "authority_tier": 1,
                    "confidence": "verified",
                    "last_verified": "2024-01-01",
                    "query_intent": "transaction_optimization,card_comparison",
                },
                "content_hash": "abc123...",
                "created_at": "2024-01-01T00:00:00Z",
                "collection_name": "card_facts",
            }
        }


class ParsedDocument(BaseModel):
    """
    Intermediate representation of a parsed document before chunking.
    """
    
    source_url: str
    card_id: str
    document_type: str
    raw_text: str
    cleaned_text: str
    sections: List[dict] = Field(
        default_factory=list,
        description="List of {title, content, level} dicts"
    )
    tables: List[dict] = Field(
        default_factory=list,
        description="List of extracted tables in markdown format"
    )
    metadata_hints: dict = Field(
        default_factory=dict,
        description="Metadata extracted from document structure"
    )

# Made with Bob
