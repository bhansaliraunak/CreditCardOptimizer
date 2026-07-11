"""
Optimization Engine Data Models

Defines structures for transaction context, user profiles, and utility scores.
"""

from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class Persona(str, Enum):
    """User persona types for weight initialization."""
    
    TRAVELER = "traveler"
    CASHBACK_OPTIMIZER = "cashback_optimizer"
    DEBT_STRESSED = "debt_stressed"
    MILESTONE_HUNTER = "milestone_hunter"
    BALANCED = "balanced"


class TransactionContext(BaseModel):
    """
    Context for a specific transaction being optimized.
    """
    
    amount_inr: float = Field(..., gt=0, description="Transaction amount in ₹")
    merchant: str = Field(..., description="Merchant name")
    category: str = Field(..., description="Spend category")
    
    # Optional context
    is_online: bool = Field(default=True, description="Online vs offline transaction")
    is_international: bool = Field(default=False, description="International transaction")
    merchant_mcc: Optional[str] = Field(default=None, description="Merchant Category Code")


class UserProfile(BaseModel):
    """
    User profile for personalized optimization.
    
    Built from conversation history and explicit user input.
    """
    
    # Identity
    user_id: str = Field(..., description="Unique user identifier")
    persona: Persona = Field(default=Persona.BALANCED, description="User persona")
    
    # Financial context
    monthly_income_inr: Optional[float] = Field(
        default=None,
        description="Monthly disposable income"
    )
    total_credit_limit_inr: Optional[float] = Field(
        default=None,
        description="Total credit limit across all cards"
    )
    current_utilization_pct: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Current credit utilization percentage"
    )
    
    # Cards held
    held_card_ids: List[str] = Field(
        default_factory=list,
        description="Card IDs user currently holds"
    )
    
    # Spending patterns (monthly averages)
    monthly_spend_by_category: Dict[str, float] = Field(
        default_factory=dict,
        description="Average monthly spend per category in ₹"
    )
    
    # Preferences
    preferred_redemption_path: Optional[str] = Field(
        default=None,
        description="User's preferred redemption path (e.g., 'travel', 'cashback')"
    )
    certainty_preference: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Preference for certainty (0=aspirational, 1=guaranteed value)"
    )
    risk_tolerance: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Risk tolerance (0=risk-averse, 1=risk-seeking)"
    )
    
    # Behavioral signals
    payment_history_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Payment reliability (1.0=always pays in full)"
    )
    liquidity_stress_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Financial stress level (0=comfortable, 1=stressed)"
    )
    
    # Travel profile (for redemption likelihood)
    annual_flights: int = Field(default=0, ge=0, description="Flights per year")
    annual_hotel_nights: int = Field(default=0, ge=0, description="Hotel nights per year")
    travels_business_class: bool = Field(
        default=False,
        description="Whether user travels business class"
    )


class UtilityBreakdown(BaseModel):
    """
    Detailed breakdown of utility components.
    """
    
    # Positive utilities (benefits)
    R_immediate_reward: float = Field(default=0.0, description="Immediate reward utility")
    M_milestone_progression: float = Field(default=0.0, description="Milestone utility")
    L_liquidity_preservation: float = Field(default=0.0, description="Liquidity utility")
    F_future_redemption: float = Field(default=0.0, description="Future redemption utility")
    O_offer_stacking: float = Field(default=0.0, description="Offer stacking utility")
    P_psychological_comfort: float = Field(default=0.0, description="Psychological utility")
    
    # Negative utilities (costs)
    D_debt_risk: float = Field(default=0.0, description="Debt risk cost")
    C_cognitive_load: float = Field(default=0.0, description="Cognitive load cost")
    X_opportunity_cost: float = Field(default=0.0, description="Opportunity cost")
    
    # Weights applied
    weights: Dict[str, float] = Field(
        default_factory=dict,
        description="Weights used for each component"
    )
    
    # Total
    total_utility: float = Field(..., description="Total weighted utility in ₹")


class UtilityScore(BaseModel):
    """
    Utility score for a card on a transaction.
    """
    
    card_id: str = Field(..., description="Card being scored")
    card_name: str = Field(..., description="Card name")
    
    # Utility
    utility_inr: float = Field(..., description="Total utility in ₹")
    breakdown: UtilityBreakdown = Field(..., description="Detailed breakdown")
    
    # Constraints
    is_eligible: bool = Field(default=True, description="Passes hard constraints")
    constraint_violations: List[str] = Field(
        default_factory=list,
        description="List of violated constraints"
    )
    soft_warnings: List[str] = Field(
        default_factory=list,
        description="Soft warnings that reduce utility"
    )
    
    # Metadata
    points_earned: float = Field(default=0.0, description="Points earned on transaction")
    effective_return_pct: float = Field(
        default=0.0,
        description="Effective return as percentage of transaction"
    )


class CardRecommendation(BaseModel):
    """
    Final card recommendation with ranking.
    """
    
    # Ranking
    rank: int = Field(..., ge=1, description="Rank (1=best)")
    card_id: str = Field(..., description="Recommended card ID")
    card_name: str = Field(..., description="Card name")
    
    # Utility
    utility_score: UtilityScore = Field(..., description="Utility score")
    
    # Explanation
    primary_reason: str = Field(..., description="Primary reason for recommendation")
    secondary_reasons: List[str] = Field(
        default_factory=list,
        description="Additional reasons"
    )
    
    # Comparison
    utility_advantage_over_next: Optional[float] = Field(
        default=None,
        description="Utility advantage over next best card in ₹"
    )
    confidence_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence in recommendation"
    )


# Made with Bob