"""
Typed fact models extracted from retrieved chunks.

These are the structured objects the optimization engine operates on.
They replace the hardcoded card JSON from the previous API-based design.
Now they are DYNAMICALLY EXTRACTED from the living knowledge base.
"""

from pydantic import BaseModel, computed_field
from typing import Optional

from ..classification import (
    CardCategory,
    FeeTier,
    classify_category,
    classify_fee_tier,
    is_fee_waiver_eligible,
)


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
    joining_fee_inr: Optional[float] = None
    annual_fee_waiver_condition: Optional[str] = None
    # Category value proposition; inferred from name/earn rates when unset.
    primary_category: Optional[CardCategory] = None
    # Set True if annual_fee_inr already includes GST (stripped before tiering).
    fee_includes_gst: bool = False
    co_brand_partner: Optional[str] = None
    reward_currency_type: Optional[str] = None
    data_freshness_date: str           # Most recent effective_date among sources
    has_recent_update: bool            # True if card_updates collection had chunks
    source_chunk_ids: list[str]        # All chunks that contributed

    @computed_field  # type: ignore[prop-decorator]
    @property
    def fee_tier(self) -> FeeTier:
        """Fee tier derived from joining/annual fee, per the tiering guidelines."""
        return classify_fee_tier(
            self.joining_fee_inr,
            self.annual_fee_inr,
            includes_gst=self.fee_includes_gst,
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def fee_tier_label(self) -> str:
        return self.fee_tier.label

    @computed_field  # type: ignore[prop-decorator]
    @property
    def fee_waiver_eligible(self) -> bool:
        return is_fee_waiver_eligible(self.annual_fee_waiver_condition)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def category(self) -> CardCategory:
        """Resolved primary category (explicit value or inferred heuristically)."""
        if self.primary_category is not None:
            return self.primary_category
        return classify_category(
            card_name=self.card_name,
            reward_currency_type=self.reward_currency_type,
            co_brand_partner=self.co_brand_partner,
            earn_rate_categories=[er.category for er in self.earn_rates],
        )

# Made with Bob
