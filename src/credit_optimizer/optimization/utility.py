"""
Utility Calculator.

Computes utility scores for cards based on extracted facts and user profile.
This is deterministic math - no LLM involved.
"""

from dataclasses import dataclass
from ..extraction.fact_schema import ExtractedCardFacts
from ..conversation.profile_builder import InferredUserProfile
from ..conversation.intent_extractor import ExtractedIntent
from .weights import OptimizationWeights


@dataclass
class UtilityBreakdown:
    """Detailed breakdown of utility calculation."""
    reward_value: float = 0.0
    milestone_value: float = 0.0
    fee_impact: float = 0.0
    liquidity_cost: float = 0.0
    flexibility: float = 0.0
    risk_penalty: float = 0.0
    total: float = 0.0
    
    def to_explanation_dict(self) -> dict:
        return {
            "reward_value": round(self.reward_value, 2),
            "milestone_value": round(self.milestone_value, 2),
            "fee_impact": round(self.fee_impact, 2),
            "total_utility": round(self.total, 2),
        }


class RetrievalBasedUtilityCalculator:
    """Calculate utility from extracted card facts."""
    
    def compute(
        self,
        facts: ExtractedCardFacts,
        intent: ExtractedIntent,
        profile: InferredUserProfile,
        weights: OptimizationWeights,
    ) -> UtilityBreakdown:
        """
        Compute utility score for a card based on extracted facts.
        """
        breakdown = UtilityBreakdown()
        
        # 1. Reward value calculation
        breakdown.reward_value = self._compute_reward_value(facts, profile)
        
        # 2. Milestone value
        breakdown.milestone_value = self._compute_milestone_value(facts, profile)
        
        # 3. Fee impact (negative)
        breakdown.fee_impact = -facts.annual_fee_inr / 1000.0  # Normalize to 0-10 scale
        
        # 4. Liquidity cost (if user has outstanding)
        if profile.has_outstanding:
            breakdown.liquidity_cost = -2.0
        
        # 5. Flexibility (more redemption options = better)
        breakdown.flexibility = min(len(facts.redemption_values) * 0.5, 3.0)
        
        # 6. Risk penalty (if recent devaluation)
        if facts.has_recent_update:
            breakdown.risk_penalty = -1.5
        
        # Apply weights and compute total
        breakdown.total = (
            breakdown.reward_value * weights.reward_value +
            breakdown.milestone_value * weights.milestone_value +
            breakdown.fee_impact * weights.fee_impact +
            breakdown.liquidity_cost * weights.liquidity_cost +
            breakdown.flexibility * weights.flexibility +
            breakdown.risk_penalty * weights.risk_penalty
        )
        
        return breakdown
    
    def _compute_reward_value(self, facts: ExtractedCardFacts, profile: InferredUserProfile) -> float:
        """
        Estimate annual reward value based on user's spend patterns.
        If no spend patterns, use card's best earn rate as a proxy.
        """
        if not facts.earn_rates:
            return 0.0
        
        # If user has spend patterns, use them
        if profile.spend_patterns:
            annual_value = 0.0
            
            for spend_pattern in profile.spend_patterns:
                # Find best matching earn rate for this spend category
                matching_rate = None
                for earn_rate in facts.earn_rates:
                    if spend_pattern.category.lower() in earn_rate.category.lower():
                        if matching_rate is None or earn_rate.points_per_100_inr > matching_rate.points_per_100_inr:
                            matching_rate = earn_rate

                if not matching_rate and facts.earn_rates:
                    # Use the best base/general rate if no category match
                    general_rates = [r for r in facts.earn_rates if any(
                        kw in r.category.lower() for kw in ("all", "other", "base", "general")
                    )]
                    matching_rate = min(general_rates, key=lambda r: r.points_per_100_inr) if general_rates else min(facts.earn_rates, key=lambda r: r.points_per_100_inr)
                
                if matching_rate:
                    # Calculate annual points
                    annual_spend = spend_pattern.monthly_amount_inr * 12
                    points_earned = (annual_spend / 100) * matching_rate.points_per_100_inr
                    
                    # Find best redemption value
                    best_value_per_point = 0.0
                    if facts.redemption_values:
                        best_value_per_point = max(r.value_per_point_inr for r in facts.redemption_values)
                    
                    annual_value += points_earned * best_value_per_point
            
            # Normalize to 0-10 scale (₹10k annual value = 10 points)
            return min(annual_value / 1000.0, 10.0)
        
        # No spend patterns - use card's best earn rate as a proxy score
        # This ensures cards with better earn rates get higher scores
        best_earn_rate = max(facts.earn_rates, key=lambda r: r.points_per_100_inr)
        best_redemption = 0.0
        if facts.redemption_values:
            best_redemption = max(r.value_per_point_inr for r in facts.redemption_values)
        
        # Assume moderate annual spend of ₹2L for scoring purposes
        assumed_annual_spend = 200000
        points_earned = (assumed_annual_spend / 100) * best_earn_rate.points_per_100_inr
        annual_value = points_earned * best_redemption
        
        # Normalize to 0-10 scale
        return min(annual_value / 1000.0, 10.0)
    
    def _compute_milestone_value(self, facts: ExtractedCardFacts, profile: InferredUserProfile) -> float:
        """
        Estimate milestone benefit value.
        """
        if not facts.milestones or not profile.monthly_spend_inr:
            return 0.0
        
        annual_spend = profile.monthly_spend_inr * 12
        milestone_value = 0.0
        
        for milestone in facts.milestones:
            if annual_spend >= milestone.threshold_inr:
                milestone_value += milestone.benefit_value_inr
        
        # Normalize to 0-5 scale
        return min(milestone_value / 1000.0, 5.0)


class RetrievalBasedConstraintChecker:
    """Check if card meets user constraints."""
    
    def check(
        self,
        facts: ExtractedCardFacts,
        intent: ExtractedIntent,
        profile: InferredUserProfile,
    ) -> dict:
        """
        Check constraints and return violations.
        """
        violations = []
        
        # Fee constraint for debt-stressed users
        if profile.has_outstanding and facts.annual_fee_inr > 2000:
            violations.append(f"High annual fee (₹{facts.annual_fee_inr}) may not be suitable given outstanding balance")
        
        # Exclusion check
        if profile.spend_patterns:
            for pattern in profile.spend_patterns:
                for exclusion in facts.exclusions:
                    if pattern.category.lower() in exclusion.excluded_category.lower():
                        violations.append(f"No rewards on {pattern.category} spending")
        
        return {
            "passes": len(violations) == 0,
            "violations": violations,
            "severity": "high" if len(violations) > 2 else "medium" if violations else "low",
        }

# Made with Bob
