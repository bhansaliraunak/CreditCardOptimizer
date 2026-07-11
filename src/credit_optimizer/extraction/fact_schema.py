"""
Typed fact models extracted from retrieved chunks.

These are the structured objects the optimization engine operates on.
They replace the hardcoded card JSON from the previous API-based design.
Now they are DYNAMICALLY EXTRACTED from the living knowledge base.
"""

from pydantic import BaseModel
from typing import Optional


class EarnRate(BaseModel):
    card_id: str
    category: str
    points_per_100_inr: float
    reward_unit: str                   # "CashPoint", "EDGE Mile"
    effective_date: str
    source_chunk_id: str               # Traceability: which chunk this came from


class RedemptionValue(BaseModel):
    card_id: str
    path_id: str
    path_description: str
    value_per_point_inr: float
    minimum_points: int
    conditions: list[str]
    effective_date: str
    source_chunk_id: str


class MilestoneRule(BaseModel):
    card_id: str
    milestone_id: str
    threshold_inr: int
    benefit_description: str
    benefit_value_inr: float           # Converted to ₹ equivalent
    resets: str
    effective_date: str
    source_chunk_id: str


class RewardExclusion(BaseModel):
    card_id: str
    excluded_category: str
    source_chunk_id: str


class ActiveOffer(BaseModel):
    card_id: str
    merchant: str
    discount_pct: float
    cap_inr: float
    valid_until: str
    source_chunk_id: str


class ExtractedCardFacts(BaseModel):
    """All structured facts extracted for a specific card from retrieved chunks."""
    card_id: str
    card_name: str
    earn_rates: list[EarnRate]
    redemption_values: list[RedemptionValue]
    milestones: list[MilestoneRule]
    exclusions: list[RewardExclusion]
    offers: list[ActiveOffer]
    annual_fee_inr: float
    data_freshness_date: str           # Most recent effective_date among sources
    has_recent_update: bool            # True if card_updates collection had chunks
    source_chunk_ids: list[str]        # All chunks that contributed

# Made with Bob
