"""
Fact Extraction Data Models

Defines structured fact objects extracted from retrieved chunks.
"""

from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field, computed_field

from ..classification import (
    CardCategory,
    FeeTier,
    classify_category,
    classify_fee_tier,
    is_fee_waiver_eligible,
)


class EarnRate(BaseModel):
    """
    Earn rate for a specific spend category.
    """
    
    category: str = Field(..., description="Spend category name")
    points_per_100: float = Field(..., description="Points earned per ₹100 spent")
    reward_unit: str = Field(..., description="Name of reward unit (e.g., 'EDGE Miles', 'Reward Points')")
    loyalty_program: Optional[str] = Field(
        default=None,
        description="Loyalty program name for co-brand cards"
    )
    effective_date: str = Field(..., description="ISO date when this rate became effective")
    authority_tier: int = Field(..., ge=1, le=6, description="Authority tier of source")
    source_chunk_id: str = Field(..., description="Chunk ID this fact was extracted from")


class RedemptionPath(BaseModel):
    """
    A redemption option for reward points.
    """
    
    path_id: str = Field(..., description="Unique identifier for this redemption path")
    description: str = Field(..., description="Human-readable description")
    value_per_point_inr: float = Field(
        ...,
        description="Value of 1 point in ₹ when redeemed via this path"
    )
    minimum_points: int = Field(..., description="Minimum points required for this redemption")
    conditions: Optional[str] = Field(
        default=None,
        description="Any conditions or restrictions"
    )
    effective_date: str = Field(..., description="ISO date when this path became available")
    source_chunk_id: str = Field(..., description="Chunk ID this fact was extracted from")


class Milestone(BaseModel):
    """
    A spending milestone with associated benefit.
    """
    
    milestone_id: str = Field(..., description="Unique identifier for this milestone")
    spend_threshold_inr: float = Field(..., description="Spending threshold in ₹")
    benefit_description: str = Field(..., description="Description of the benefit")
    benefit_value_inr: Optional[float] = Field(
        default=None,
        description="Estimated value of benefit in ₹"
    )
    benefit_category: str = Field(
        ...,
        description="Typed benefit category: bonus_points, free_night_award, status_upgrade, voucher, fee_waiver, lounge_access, travel_insurance, none"
    )
    reset_period: str = Field(
        ...,
        description="How often milestone resets: annual, quarterly, monthly, lifetime"
    )
    effective_date: str = Field(..., description="ISO date when this milestone became active")
    source_chunk_id: str = Field(..., description="Chunk ID this fact was extracted from")


class ActiveOffer(BaseModel):
    """
    A time-limited merchant offer.
    """
    
    merchant: str = Field(..., description="Merchant name")
    discount_description: str = Field(..., description="Discount amount or percentage")
    cap_inr: Optional[float] = Field(default=None, description="Maximum discount cap in ₹")
    valid_until: str = Field(..., description="ISO date when offer expires")
    conditions: Optional[str] = Field(default=None, description="Offer conditions")
    source_chunk_id: str = Field(..., description="Chunk ID this fact was extracted from")


class ExtractionQualityFlags(BaseModel):
    """
    Quality and completeness flags for extracted facts.
    """
    
    data_freshness_date: str = Field(
        ...,
        description="Most recent effective_date among all extracted facts (ISO format)"
    )
    has_recent_update: bool = Field(
        default=False,
        description="Whether any chunk came from card_updates collection"
    )
    has_loyalty_program_update: bool = Field(
        default=False,
        description="Whether any chunk came from loyalty_program_document"
    )
    extraction_completeness: List[str] = Field(
        default_factory=list,
        description="List of fact types successfully extracted"
    )
    has_conflict: bool = Field(
        default=False,
        description="Whether retrieval detected conflicting sources"
    )
    missing_fact_types: List[str] = Field(
        default_factory=list,
        description="Expected fact types that were not extracted"
    )


class ExtractedCardFacts(BaseModel):
    """
    Complete structured facts for a credit card.
    
    This is the output of the fact extraction process,
    ready for the optimization engine.
    """
    
    # Card identity (hydrated from metadata, not LLM output)
    card_id: str = Field(..., description="Canonical card identifier")
    card_name: str = Field(..., description="Full card name")
    issuer: str = Field(..., description="Issuing bank")
    card_family: str = Field(..., description="Card family or 'none'")
    co_brand_partner: str = Field(..., description="Co-brand partner or 'none'")
    co_brand_loyalty_program: str = Field(..., description="Loyalty program or 'none'")
    reward_currency_type: str = Field(
        ...,
        description="issuer_points, co_brand_loyalty_points, or cashback"
    )
    
    # Extracted facts
    earn_rates: List[EarnRate] = Field(
        default_factory=list,
        description="Earn rates by category"
    )
    redemption_paths: List[RedemptionPath] = Field(
        default_factory=list,
        description="Available redemption options"
    )
    milestones: List[Milestone] = Field(
        default_factory=list,
        description="Spending milestones"
    )
    exclusions: List[str] = Field(
        default_factory=list,
        description="Categories that earn zero points"
    )
    active_offers: List[ActiveOffer] = Field(
        default_factory=list,
        description="Time-limited merchant offers"
    )
    
    # Fees
    annual_fee_inr: Optional[float] = Field(
        default=None,
        description="Annual fee including GST"
    )
    annual_fee_waiver_condition: Optional[str] = Field(
        default=None,
        description="Condition for fee waiver"
    )
    joining_fee_inr: Optional[float] = Field(
        default=None,
        description="Joining fee including GST"
    )

    # Classification (per credit-card tiering guidelines)
    primary_category: Optional[CardCategory] = Field(
        default=None,
        description="Primary value proposition; inferred from identity/earn rates if unset"
    )

    # Quality metadata
    quality_flags: ExtractionQualityFlags = Field(
        ...,
        description="Extraction quality and completeness flags"
    )
    
    # Extraction metadata
    extracted_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="When extraction was performed"
    )
    extraction_source: str = Field(
        default="llm",
        description="Extraction method: llm, manual, or hybrid"
    )

    # Fees on this model are stored *including* GST, so GST is stripped before
    # tier classification to comply with the guidelines.
    @computed_field  # type: ignore[prop-decorator]
    @property
    def fee_tier(self) -> FeeTier:
        """Fee tier derived from joining/annual fee (excluding GST)."""
        return classify_fee_tier(
            self.joining_fee_inr,
            self.annual_fee_inr,
            includes_gst=True,
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def fee_tier_label(self) -> str:
        return self.fee_tier.label

    @computed_field  # type: ignore[prop-decorator]
    @property
    def fee_waiver_eligible(self) -> bool:
        """Whether the annual fee can be waived on a spend threshold."""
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