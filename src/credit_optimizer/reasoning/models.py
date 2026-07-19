"""
Reasoning Orchestrator Data Models

Defines query types, reasoning context, and orchestration results.
"""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class QueryType(str, Enum):
    """Types of queries the orchestrator can handle."""
    
    TRANSACTION_OPTIMIZATION = "transaction_optimization"
    CARD_COMPARISON = "card_comparison"
    MILESTONE_ADVICE = "milestone_advice"
    ACQUISITION = "acquisition"
    REDEMPTION = "redemption"
    DEVALUATION_IMPACT = "devaluation_impact"
    GENERAL_STRATEGY = "general_strategy"
    # Generic "best card?" / "which card should I get?" request that must be
    # met with clarifying questions before any specific recommendation.
    BROAD_RECOMMENDATION = "broad_recommendation"
    UNKNOWN = "unknown"


class QueryIntent(BaseModel):
    """
    Extracted intent from user query.
    
    Parsed by conversation layer, used by orchestrator for routing.
    """
    
    query_type: QueryType = Field(..., description="Type of query")
    
    # Transaction context (for transaction_optimization)
    transaction_amount_inr: Optional[float] = Field(
        default=None,
        description="Transaction amount if specified"
    )
    merchant: Optional[str] = Field(
        default=None,
        description="Merchant name if specified"
    )
    category: Optional[str] = Field(
        default=None,
        description="Spend category if specified"
    )
    
    # Card filters
    specific_card_ids: List[str] = Field(
        default_factory=list,
        description="Specific cards mentioned by user"
    )
    issuer_filter: Optional[str] = Field(
        default=None,
        description="Issuer filter (e.g., 'HDFC', 'Axis')"
    )
    card_family_filter: Optional[str] = Field(
        default=None,
        description="Card family filter (e.g., 'premium', 'travel')"
    )
    
    # Milestone context (for milestone_advice)
    milestone_card_id: Optional[str] = Field(
        default=None,
        description="Card for milestone query"
    )
    current_spend_inr: Optional[float] = Field(
        default=None,
        description="Current spend toward milestone"
    )
    
    # Redemption context (for redemption queries)
    redemption_card_id: Optional[str] = Field(
        default=None,
        description="Card for redemption query"
    )
    redemption_path: Optional[str] = Field(
        default=None,
        description="Specific redemption path mentioned"
    )
    
    # Devaluation context (for devaluation_impact)
    devaluation_card_id: Optional[str] = Field(
        default=None,
        description="Card affected by devaluation"
    )
    devaluation_date: Optional[str] = Field(
        default=None,
        description="Date of devaluation if mentioned"
    )
    
    # General flags
    include_held_cards_only: bool = Field(
        default=False,
        description="Whether to consider only cards user holds"
    )
    include_acquisition_candidates: bool = Field(
        default=False,
        description="Whether to consider cards user doesn't hold"
    )
    
    # Confidence
    extraction_confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence in intent extraction"
    )


class ReasoningContext(BaseModel):
    """
    Complete context for reasoning orchestration.
    
    Combines query intent with user profile and session state.
    """
    
    # Query
    query_intent: QueryIntent = Field(..., description="Extracted query intent")
    original_query: str = Field(..., description="Original user query text")
    
    # User context (from conversation layer)
    user_id: str = Field(..., description="User identifier")
    held_card_ids: List[str] = Field(
        default_factory=list,
        description="Cards user currently holds"
    )
    monthly_spend_by_category: Dict[str, float] = Field(
        default_factory=dict,
        description="User's spend pattern"
    )
    
    # Session metadata
    session_id: str = Field(..., description="Conversation session ID")
    turn_number: int = Field(default=1, description="Turn number in conversation")
    
    # Orchestration hints
    require_explanation: bool = Field(
        default=True,
        description="Whether to generate detailed explanation"
    )
    max_candidates: int = Field(
        default=10,
        description="Maximum number of candidate cards to evaluate"
    )


class ReasoningResult(BaseModel):
    """
    Result of orchestrated reasoning pipeline.
    
    Contains recommendations, explanations, and metadata.
    """
    
    # Primary result
    query_type: QueryType = Field(..., description="Type of query processed")
    success: bool = Field(..., description="Whether reasoning succeeded")
    
    # Recommendations (for transaction_optimization, acquisition)
    top_card_id: Optional[str] = Field(
        default=None,
        description="Top recommended card ID"
    )
    top_card_name: Optional[str] = Field(
        default=None,
        description="Top recommended card name"
    )
    top_card_utility_inr: Optional[float] = Field(
        default=None,
        description="Utility of top card in ₹"
    )
    
    # Alternative recommendations
    alternative_cards: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Alternative card recommendations with utilities"
    )
    
    # Comparison results (for card_comparison)
    comparison_table: Optional[Dict[str, Dict[str, Any]]] = Field(
        default=None,
        description="Side-by-side comparison of cards"
    )
    
    # Milestone results (for milestone_advice)
    milestone_progress: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Milestone progress and recommendations"
    )
    
    # Redemption results (for redemption queries)
    redemption_analysis: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Redemption timing and value analysis"
    )
    
    # Devaluation results (for devaluation_impact)
    devaluation_impact: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Impact analysis of devaluation"
    )
    
    # Strategy results (for general_strategy)
    portfolio_assessment: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Overall portfolio assessment"
    )
    
    # Explanation
    explanation: str = Field(
        default="",
        description="Natural language explanation of result"
    )
    
    # Metadata
    source_citations: List[str] = Field(
        default_factory=list,
        description="Chunk IDs used in reasoning"
    )
    has_recent_update: bool = Field(
        default=False,
        description="Whether any card had recent updates"
    )
    confidence_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Overall confidence in result"
    )
    
    # Warnings
    warnings: List[str] = Field(
        default_factory=list,
        description="Warnings or caveats about the result"
    )
    
    # Disambiguation (if query was ambiguous)
    disambiguation_needed: bool = Field(
        default=False,
        description="Whether user clarification is needed"
    )
    disambiguation_options: List[str] = Field(
        default_factory=list,
        description="Options for user to clarify"
    )

    # Clarifying questions (for broad recommendation queries)
    clarifying_questions_needed: bool = Field(
        default=False,
        description="Whether broad-query clarifying questions must be asked first"
    )
    clarifying_questions: List[str] = Field(
        default_factory=list,
        description="Profiling questions to ask before recommending"
    )
    
    # Error information (if success=False)
    error_message: Optional[str] = Field(
        default=None,
        description="Error message if reasoning failed"
    )
    error_type: Optional[str] = Field(
        default=None,
        description="Type of error"
    )


# Made with Bob