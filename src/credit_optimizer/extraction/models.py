"""Fact extraction data models."""

from datetime import datetime
from typing import List, Optional

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


class EarnRate(BaseModel):
    """Earn rate for a specific spend category."""

    model_config = ConfigDict(populate_by_name=True)

    category: str = Field(..., description="Spend category name")
    points_per_100: float = Field(
        ...,
        validation_alias=AliasChoices("points_per_100", "points_per_100_inr"),
        description="Points earned per 100 INR spent",
    )
    reward_unit: str = Field(..., description="Name of reward unit")
    loyalty_program: Optional[str] = None
    effective_date: str
    authority_tier: int = Field(..., ge=1, le=6)
    source_chunk_id: str = ""

    @property
    def points_per_100_inr(self) -> float:
        return self.points_per_100


class RedemptionPath(BaseModel):
    """A redemption option for reward points."""

    model_config = ConfigDict(populate_by_name=True)

    path_id: str
    description: str = Field(
        ...,
        validation_alias=AliasChoices("description", "path_description"),
    )
    value_per_point_inr: float
    minimum_points: int
    conditions: Optional[str | list[str]] = None
    effective_date: str
    source_chunk_id: str = ""

    @property
    def path_description(self) -> str:
        return self.description

    @field_validator("conditions")
    @classmethod
    def normalize_conditions(cls, value):
        if isinstance(value, list):
            return ", ".join(str(item) for item in value)
        return value


class Milestone(BaseModel):
    """A spending milestone with associated benefit."""

    model_config = ConfigDict(populate_by_name=True)

    milestone_id: str = ""
    spend_threshold_inr: float = Field(
        ...,
        validation_alias=AliasChoices("spend_threshold_inr", "threshold_inr"),
    )
    benefit_description: str
    benefit_value_inr: Optional[float] = None
    benefit_category: str
    reset_period: str
    effective_date: str
    source_chunk_id: str = ""

    @property
    def threshold_inr(self) -> float:
        return self.spend_threshold_inr


class ActiveOffer(BaseModel):
    """A time-limited merchant offer."""

    merchant: str
    discount_description: str
    cap_inr: Optional[float] = None
    valid_until: str
    conditions: Optional[str] = None
    source_chunk_id: str = ""


class ExtractionQualityFlags(BaseModel):
    """Quality and completeness flags for extracted facts."""

    data_freshness_date: str
    has_recent_update: bool = False
    has_loyalty_program_update: bool = False
    extraction_completeness: List[str] = Field(default_factory=list)
    has_conflict: bool = False
    missing_fact_types: List[str] = Field(default_factory=list)


class ExtractedCardFacts(BaseModel):
    """Complete structured facts for a credit card."""

    model_config = ConfigDict(populate_by_name=True)

    card_id: str
    card_name: str
    issuer: str
    card_status: str = "active"
    card_family: str = "none"
    co_brand_partner: str = "none"
    co_brand_loyalty_program: str = "none"
    reward_currency_type: str = "issuer_points"

    earn_rates: List[EarnRate] = Field(default_factory=list)
    redemption_paths: List[RedemptionPath] = Field(default_factory=list)
    milestones: List[Milestone] = Field(default_factory=list)
    exclusions: List[str] = Field(default_factory=list)
    active_offers: List[ActiveOffer] = Field(default_factory=list)

    annual_fee_inr: Optional[float] = None
    annual_fee_waiver_condition: Optional[str] = None
    joining_fee_inr: Optional[float] = None

    quality_flags: ExtractionQualityFlags = Field(
        default_factory=lambda: ExtractionQualityFlags(data_freshness_date="unknown")
    )
    data_freshness_date: Optional[str] = None
    has_recent_update: bool = False
    source_chunk_ids: List[str] = Field(default_factory=list)

    extracted_at: datetime = Field(default_factory=datetime.utcnow)
    extraction_source: str = "llm"


# Made with Bob
