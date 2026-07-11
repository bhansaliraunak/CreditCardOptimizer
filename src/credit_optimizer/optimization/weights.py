"""
Weight configuration for utility calculation.
Weights determine how much each factor contributes to the final utility score.
"""

from enum import Enum
from dataclasses import dataclass


class UserPersona(Enum):
    BALANCED = "balanced"
    TRAVELER = "traveler"
    CASHBACK_OPTIMIZER = "cashback_optimizer"
    MILESTONE_HUNTER = "milestone_hunter"
    DEBT_STRESSED = "debt_stressed"


class RiskTolerance(Enum):
    CONSERVATIVE = "conservative"
    MODERATE = "moderate"
    AGGRESSIVE = "aggressive"


@dataclass
class OptimizationWeights:
    """Weights for different utility components."""
    reward_value: float = 0.40
    milestone_value: float = 0.20
    fee_impact: float = 0.15
    liquidity_cost: float = 0.10
    flexibility: float = 0.10
    risk_penalty: float = 0.05


def get_weights(
    persona: UserPersona = UserPersona.BALANCED,
    risk_tolerance: RiskTolerance = RiskTolerance.MODERATE,
    liquidity_stress_score: float = 0.0,
) -> OptimizationWeights:
    """
    Get optimization weights based on user profile.
    
    Args:
        persona: User's spending/reward persona
        risk_tolerance: How conservative vs aggressive
        liquidity_stress_score: 0.0-1.0, higher = more cash-strapped
    """
    weights = OptimizationWeights()
    
    # Adjust based on persona
    if persona == UserPersona.TRAVELER:
        weights.reward_value = 0.50
        weights.milestone_value = 0.25
        weights.fee_impact = 0.10
    elif persona == UserPersona.CASHBACK_OPTIMIZER:
        weights.reward_value = 0.55
        weights.fee_impact = 0.20
        weights.milestone_value = 0.10
    elif persona == UserPersona.MILESTONE_HUNTER:
        weights.milestone_value = 0.45
        weights.reward_value = 0.30
    elif persona == UserPersona.DEBT_STRESSED:
        weights.fee_impact = 0.35
        weights.liquidity_cost = 0.25
        weights.reward_value = 0.25
        weights.risk_penalty = 0.15
    
    # Adjust based on risk tolerance
    if risk_tolerance == RiskTolerance.CONSERVATIVE:
        weights.fee_impact += 0.05
        weights.risk_penalty += 0.05
        weights.reward_value -= 0.10
    elif risk_tolerance == RiskTolerance.AGGRESSIVE:
        weights.reward_value += 0.10
        weights.milestone_value += 0.05
        weights.fee_impact -= 0.10
        weights.risk_penalty -= 0.05
    
    # Adjust for liquidity stress
    if liquidity_stress_score > 0.5:
        weights.liquidity_cost += 0.10
        weights.fee_impact += 0.10
        weights.reward_value -= 0.15
        weights.milestone_value -= 0.05
    
    return weights

# Made with Bob
