"""
Optimization Engine

Computes utility scores for card recommendations using a 9-component
deterministic mathematical function.

Utility Function:
U(c,t,u,e) = αR + βM + γL + δF + εO + ζP − ηD − θC − λX

Where:
- R: Immediate reward utility
- M: Milestone progression utility
- L: Liquidity preservation utility
- F: Future redemption utility
- O: Offer stacking utility
- P: Psychological comfort utility
- D: Debt risk cost
- C: Cognitive load cost
- X: Opportunity cost
"""

import math
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta

from ..extraction.models import (
    ExtractedCardFacts,
    EarnRate,
    RedemptionPath,
    Milestone,
    ActiveOffer,
)
from .models import (
    TransactionContext,
    UserProfile,
    UtilityScore,
    UtilityBreakdown,
    CardRecommendation,
    Persona,
)


class OptimizationEngine:
    """
    Deterministic optimization engine for card recommendations.
    
    Computes utility scores using a 9-component mathematical function
    with personalized weights based on user profile and persona.
    """
    
    # Persona-based weight priors
    PERSONA_WEIGHTS: Dict[Persona, Dict[str, float]] = {
        Persona.TRAVELER: {
            "alpha": 0.6,   # R: Immediate reward (moderate)
            "beta": 0.8,    # M: Milestone progression (high)
            "gamma": 0.4,   # L: Liquidity preservation (low)
            "delta": 0.9,   # F: Future redemption (very high)
            "epsilon": 0.5, # O: Offer stacking (moderate)
            "zeta": 0.7,    # P: Psychological comfort (high)
            "eta": 0.3,     # D: Debt risk (low concern)
            "theta": 0.4,   # C: Cognitive load (low concern)
            "lambda": 0.6,  # X: Opportunity cost (moderate)
        },
        Persona.CASHBACK_OPTIMIZER: {
            "alpha": 1.0,   # R: Immediate reward (very high)
            "beta": 0.5,    # M: Milestone progression (moderate)
            "gamma": 0.6,   # L: Liquidity preservation (moderate)
            "delta": 0.3,   # F: Future redemption (low)
            "epsilon": 0.8, # O: Offer stacking (high)
            "zeta": 0.5,    # P: Psychological comfort (moderate)
            "eta": 0.4,     # D: Debt risk (moderate concern)
            "theta": 0.3,   # C: Cognitive load (low concern)
            "lambda": 0.7,  # X: Opportunity cost (high)
        },
        Persona.DEBT_STRESSED: {
            "alpha": 0.7,   # R: Immediate reward (high)
            "beta": 0.3,    # M: Milestone progression (low)
            "gamma": 0.9,   # L: Liquidity preservation (very high)
            "delta": 0.2,   # F: Future redemption (very low)
            "epsilon": 0.4, # O: Offer stacking (low)
            "zeta": 0.8,    # P: Psychological comfort (high)
            "eta": 1.0,     # D: Debt risk (very high concern)
            "theta": 0.6,   # C: Cognitive load (moderate concern)
            "lambda": 0.5,  # X: Opportunity cost (moderate)
        },
        Persona.MILESTONE_HUNTER: {
            "alpha": 0.5,   # R: Immediate reward (moderate)
            "beta": 1.0,    # M: Milestone progression (very high)
            "gamma": 0.4,   # L: Liquidity preservation (low)
            "delta": 0.7,   # F: Future redemption (high)
            "epsilon": 0.6, # O: Offer stacking (moderate)
            "zeta": 0.6,    # P: Psychological comfort (moderate)
            "eta": 0.4,     # D: Debt risk (moderate concern)
            "theta": 0.5,   # C: Cognitive load (moderate concern)
            "lambda": 0.6,  # X: Opportunity cost (moderate)
        },
        Persona.BALANCED: {
            "alpha": 0.7,   # R: Immediate reward (high)
            "beta": 0.6,    # M: Milestone progression (moderate)
            "gamma": 0.6,   # L: Liquidity preservation (moderate)
            "delta": 0.6,   # F: Future redemption (moderate)
            "epsilon": 0.5, # O: Offer stacking (moderate)
            "zeta": 0.6,    # P: Psychological comfort (moderate)
            "eta": 0.6,     # D: Debt risk (moderate concern)
            "theta": 0.5,   # C: Cognitive load (moderate concern)
            "lambda": 0.6,  # X: Opportunity cost (moderate)
        },
    }
    
    def __init__(self):
        """Initialize optimization engine."""
        pass
    
    def optimize(
        self,
        transaction: TransactionContext,
        user_profile: UserProfile,
        candidate_cards: List[ExtractedCardFacts],
    ) -> List[CardRecommendation]:
        """
        Compute utility scores for all candidate cards and rank them.
        
        Args:
            transaction: Transaction context
            user_profile: User profile for personalization
            candidate_cards: List of candidate cards with extracted facts
            
        Returns:
            Ranked list of card recommendations
        """
        # Compute personalized weights
        weights = self._compute_weights(user_profile)
        
        # Compute utility for each card
        utility_scores: List[UtilityScore] = []
        for card in candidate_cards:
            # Check hard constraints
            is_eligible, violations = self._check_hard_constraints(
                card, user_profile, transaction
            )
            
            if not is_eligible:
                # Card fails hard constraints, assign zero utility
                utility_scores.append(
                    UtilityScore(
                        card_id=card.card_id,
                        card_name=card.card_name,
                        utility_inr=0.0,
                        breakdown=UtilityBreakdown(total_utility=0.0),
                        is_eligible=False,
                        constraint_violations=violations,
                    )
                )
                continue
            
            # Compute utility components
            breakdown = self._compute_utility_breakdown(
                card, transaction, user_profile, weights
            )
            
            # Check soft constraints (warnings that reduce utility)
            soft_warnings = self._check_soft_constraints(
                card, user_profile, transaction
            )
            
            # Apply soft constraint penalties
            total_utility = breakdown.total_utility
            for warning in soft_warnings:
                total_utility *= 0.9  # 10% penalty per warning
            
            # Compute effective return percentage
            effective_return_pct = (
                (total_utility / transaction.amount_inr) * 100
                if transaction.amount_inr > 0
                else 0.0
            )
            
            utility_scores.append(
                UtilityScore(
                    card_id=card.card_id,
                    card_name=card.card_name,
                    utility_inr=total_utility,
                    breakdown=breakdown,
                    is_eligible=True,
                    constraint_violations=[],
                    soft_warnings=soft_warnings,
                    points_earned=breakdown.R_immediate_reward / self._estimate_point_value(card),
                    effective_return_pct=effective_return_pct,
                )
            )
        
        # Sort by utility (descending)
        utility_scores.sort(key=lambda x: x.utility_inr, reverse=True)
        
        # Convert to recommendations
        recommendations: List[CardRecommendation] = []
        for rank, score in enumerate(utility_scores, start=1):
            if not score.is_eligible:
                continue  # Skip ineligible cards
            
            # Compute utility advantage over next card
            utility_advantage = None
            if rank < len(utility_scores):
                next_score = utility_scores[rank]
                if next_score.is_eligible:
                    utility_advantage = score.utility_inr - next_score.utility_inr
            
            # Generate explanation
            primary_reason, secondary_reasons = self._generate_explanation(
                score, transaction, user_profile
            )
            
            recommendations.append(
                CardRecommendation(
                    rank=rank,
                    card_id=score.card_id,
                    card_name=score.card_name,
                    utility_score=score,
                    primary_reason=primary_reason,
                    secondary_reasons=secondary_reasons,
                    utility_advantage_over_next=utility_advantage,
                    confidence_score=self._compute_confidence(score, user_profile),
                )
            )
        
        return recommendations
    
    def _compute_weights(self, user_profile: UserProfile) -> Dict[str, float]:
        """
        Compute personalized weights based on user profile.
        
        Starts with persona priors and adjusts based on behavioral signals.
        """
        # Start with persona priors
        weights = self.PERSONA_WEIGHTS[user_profile.persona].copy()
        
        # Adjust based on liquidity stress
        if user_profile.liquidity_stress_score > 0.5:
            # Increase liquidity preservation weight
            weights["gamma"] *= (1.0 + user_profile.liquidity_stress_score)
            # Increase debt risk concern
            weights["eta"] *= (1.0 + user_profile.liquidity_stress_score)
            # Decrease future redemption weight
            weights["delta"] *= (1.0 - user_profile.liquidity_stress_score * 0.5)
        
        # Adjust based on payment history
        if user_profile.payment_history_score < 0.8:
            # Increase debt risk concern
            weights["eta"] *= (2.0 - user_profile.payment_history_score)
        
        # Adjust based on certainty preference
        if user_profile.certainty_preference > 0.7:
            # Increase immediate reward weight
            weights["alpha"] *= (1.0 + user_profile.certainty_preference * 0.3)
            # Decrease future redemption weight
            weights["delta"] *= (1.0 - user_profile.certainty_preference * 0.3)
        
        return weights
    
    def _compute_utility_breakdown(
        self,
        card: ExtractedCardFacts,
        transaction: TransactionContext,
        user_profile: UserProfile,
        weights: Dict[str, float],
    ) -> UtilityBreakdown:
        """
        Compute detailed utility breakdown for a card.
        """
        # R: Immediate reward utility
        R = self._compute_immediate_reward(card, transaction)
        
        # M: Milestone progression utility
        M = self._compute_milestone_utility(card, transaction, user_profile)
        
        # L: Liquidity preservation utility
        L = self._compute_liquidity_utility(card, transaction, user_profile)
        
        # F: Future redemption utility
        F = self._compute_future_redemption_utility(card, transaction, user_profile)
        
        # O: Offer stacking utility
        O = self._compute_offer_stacking_utility(card, transaction)
        
        # P: Psychological comfort utility
        P = self._compute_psychological_utility(card, user_profile)
        
        # D: Debt risk cost
        D = self._compute_debt_risk_cost(card, transaction, user_profile)
        
        # C: Cognitive load cost
        C = self._compute_cognitive_load_cost(card, user_profile)
        
        # X: Opportunity cost
        X = self._compute_opportunity_cost(card, transaction, user_profile)
        
        # Compute total weighted utility
        total_utility = (
            weights["alpha"] * R +
            weights["beta"] * M +
            weights["gamma"] * L +
            weights["delta"] * F +
            weights["epsilon"] * O +
            weights["zeta"] * P -
            weights["eta"] * D -
            weights["theta"] * C -
            weights["lambda"] * X
        )
        
        return UtilityBreakdown(
            R_immediate_reward=R,
            M_milestone_progression=M,
            L_liquidity_preservation=L,
            F_future_redemption=F,
            O_offer_stacking=O,
            P_psychological_comfort=P,
            D_debt_risk=D,
            C_cognitive_load=C,
            X_opportunity_cost=X,
            weights=weights,
            total_utility=total_utility,
        )
    
    # ========================================================================
    # POSITIVE UTILITY COMPONENTS (Benefits)
    # ========================================================================
    
    def _compute_immediate_reward(
        self,
        card: ExtractedCardFacts,
        transaction: TransactionContext,
    ) -> float:
        """
        R: Immediate reward utility (points/cashback earned).
        
        Returns utility in ₹.
        """
        # Find best matching earn rate for transaction category
        best_earn_rate = self._find_best_earn_rate(card, transaction)
        
        if not best_earn_rate:
            return 0.0
        
        # Compute points earned
        points_per_100 = best_earn_rate.points_per_100_inr
        points_earned = (transaction.amount_inr / 100.0) * points_per_100
        
        # Value points
        point_value_inr = self._value_points(
            points_earned,
            best_earn_rate.reward_unit,
            card.redemption_paths,
            user_profile=None,  # Use default valuation
        )
        
        return point_value_inr
    
    def _compute_milestone_utility(
        self,
        card: ExtractedCardFacts,
        transaction: TransactionContext,
        user_profile: UserProfile,
    ) -> float:
        """
        M: Milestone progression utility.
        
        Returns utility in ₹ based on progress toward milestones.
        """
        if not card.milestones:
            return 0.0
        
        total_milestone_utility = 0.0
        
        for milestone in card.milestones:
            # Estimate current progress (would need spend tracking in production)
            # For now, use monthly spend pattern
            category_spend = user_profile.monthly_spend_by_category.get(
                transaction.category, 0.0
            )
            
            # Estimate progress toward milestone
            threshold = milestone.threshold_inr
            current_progress = category_spend  # Simplified
            
            # Compute marginal utility of this transaction
            if current_progress < threshold:
                remaining = threshold - current_progress
                progress_made = min(transaction.amount_inr, remaining)
                progress_pct = progress_made / threshold
                
                # Value the milestone benefit
                benefit_value = self._value_milestone_benefit(milestone)
                
                # Marginal utility = (progress %) × (benefit value)
                marginal_utility = progress_pct * benefit_value
                
                # Discount by probability of reaching milestone
                reach_probability = self._estimate_milestone_reach_probability(
                    current_progress, threshold, user_profile
                )
                
                total_milestone_utility += marginal_utility * reach_probability
        
        return total_milestone_utility
    
    def _compute_liquidity_utility(
        self,
        card: ExtractedCardFacts,
        transaction: TransactionContext,
        user_profile: UserProfile,
    ) -> float:
        """
        L: Liquidity preservation utility.
        
        Returns utility in ₹ based on preserving cash flow.
        """
        # Interest-free period value
        # Assume 45-day average interest-free period
        days_interest_free = 45
        
        # Opportunity cost of capital (conservative 6% annual)
        annual_rate = 0.06
        daily_rate = annual_rate / 365
        
        # Value of delaying payment
        liquidity_value = transaction.amount_inr * daily_rate * days_interest_free
        
        # Scale by user's liquidity stress
        liquidity_value *= (1.0 + user_profile.liquidity_stress_score)
        
        return liquidity_value
    
    def _compute_future_redemption_utility(
        self,
        card: ExtractedCardFacts,
        transaction: TransactionContext,
        user_profile: UserProfile,
    ) -> float:
        """
        F: Future redemption utility (aspirational value).
        
        Returns utility in ₹ based on potential future redemptions.
        """
        # Find best earn rate
        best_earn_rate = self._find_best_earn_rate(card, transaction)
        
        if not best_earn_rate:
            return 0.0
        
        # Compute points earned
        points_per_100 = best_earn_rate.points_per_100_inr
        points_earned = (transaction.amount_inr / 100.0) * points_per_100
        
        # Value points at aspirational redemption rate
        aspirational_value = self._value_points_aspirational(
            points_earned,
            best_earn_rate.reward_unit,
            card.redemption_paths,
            user_profile,
        )
        
        # Discount by redemption likelihood
        redemption_likelihood = self._estimate_redemption_likelihood(
            card, user_profile
        )
        
        # Discount by time value (assume 1 year to redemption)
        time_discount = 0.95  # 5% annual discount
        
        future_value = aspirational_value * redemption_likelihood * time_discount
        
        return future_value
    
    def _compute_offer_stacking_utility(
        self,
        card: ExtractedCardFacts,
        transaction: TransactionContext,
    ) -> float:
        """
        O: Offer stacking utility.
        
        Returns utility in ₹ from active offers.
        """
        if not card.active_offers:
            return 0.0
        
        total_offer_value = 0.0
        
        for offer in card.active_offers:
            # Check if offer applies to this merchant
            if offer.merchant.lower() in transaction.merchant.lower():
                # Compute offer value
                discount_value = min(
                    transaction.amount_inr * (offer.discount_pct / 100.0),
                    offer.cap_inr if offer.cap_inr else float('inf')
                )
                
                total_offer_value += discount_value
        
        return total_offer_value
    
    def _compute_psychological_utility(
        self,
        card: ExtractedCardFacts,
        user_profile: UserProfile,
    ) -> float:
        """
        P: Psychological comfort utility.
        
        Returns utility in ₹ based on card prestige and user comfort.
        """
        # Base psychological value (varies by card tier)
        # This is a simplified model; in production would use card tier
        base_value = 50.0  # ₹50 base psychological value
        
        # Scale by user's risk tolerance (higher tolerance = less need for comfort)
        comfort_value = base_value * (1.0 - user_profile.risk_tolerance * 0.5)
        
        # Bonus if user already holds this card (familiarity)
        if card.card_id in user_profile.held_card_ids:
            comfort_value *= 1.5
        
        return comfort_value
    
    # ========================================================================
    # NEGATIVE UTILITY COMPONENTS (Costs)
    # ========================================================================
    
    def _compute_debt_risk_cost(
        self,
        card: ExtractedCardFacts,
        transaction: TransactionContext,
        user_profile: UserProfile,
    ) -> float:
        """
        D: Debt risk cost.
        
        Returns cost in ₹ based on risk of carrying debt.
        """
        # Estimate probability of not paying in full
        default_probability = 1.0 - user_profile.payment_history_score
        
        # Estimate interest cost if debt is carried
        # Assume 3.5% monthly interest rate (42% APR)
        monthly_interest_rate = 0.035
        expected_interest = transaction.amount_inr * monthly_interest_rate
        
        # Expected debt cost
        debt_cost = expected_interest * default_probability
        
        # Scale by liquidity stress
        debt_cost *= (1.0 + user_profile.liquidity_stress_score)
        
        return debt_cost
    
    def _compute_cognitive_load_cost(
        self,
        card: ExtractedCardFacts,
        user_profile: UserProfile,
    ) -> float:
        """
        C: Cognitive load cost.
        
        Returns cost in ₹ based on complexity of using the card.
        """
        # Base cognitive cost
        base_cost = 20.0  # ₹20 base cost
        
        # Increase cost for complex earn structures
        if len(card.earn_rates) > 5:
            base_cost *= 1.5
        
        # Increase cost for many milestones
        if len(card.milestones) > 3:
            base_cost *= 1.3
        
        # Decrease cost if user already holds card (familiarity)
        if card.card_id in user_profile.held_card_ids:
            base_cost *= 0.5
        
        return base_cost
    
    def _compute_opportunity_cost(
        self,
        card: ExtractedCardFacts,
        transaction: TransactionContext,
        user_profile: UserProfile,
    ) -> float:
        """
        X: Opportunity cost.
        
        Returns cost in ₹ based on foregone alternatives.
        """
        # Simplified: assume opportunity cost is 2% of transaction
        # (i.e., there's always a 2% cashback card available)
        baseline_return = transaction.amount_inr * 0.02
        
        # Compute this card's return
        this_card_return = self._compute_immediate_reward(card, transaction)
        
        # Opportunity cost is the difference (if negative)
        opportunity_cost = max(0.0, baseline_return - this_card_return)
        
        return opportunity_cost
    
    # ========================================================================
    # HELPER METHODS
    # ========================================================================
    
    def _find_best_earn_rate(
        self,
        card: ExtractedCardFacts,
        transaction: TransactionContext,
    ) -> Optional[EarnRate]:
        """Find the best matching earn rate for a transaction."""
        if not card.earn_rates:
            return None
        
        # Try to find category-specific rate
        for earn_rate in card.earn_rates:
            if earn_rate.category.lower() in transaction.category.lower():
                return earn_rate
        
        # Fall back to base rate (usually "all other spends")
        for earn_rate in card.earn_rates:
            if "all" in earn_rate.category.lower() or "other" in earn_rate.category.lower():
                return earn_rate
        
        # Return first rate as last resort
        return card.earn_rates[0] if card.earn_rates else None
    
    def _value_points(
        self,
        points: float,
        reward_unit: str,
        redemption_paths: List[RedemptionPath],
        user_profile: Optional[UserProfile],
    ) -> float:
        """
        Value points at conservative redemption rate.
        
        Returns value in ₹.
        """
        if not redemption_paths:
            # Default: 1 point = ₹0.25 (conservative)
            return points * 0.25
        
        # Find best redemption path
        best_value_per_point = max(
            path.value_per_point_inr for path in redemption_paths
        )
        
        # Use conservative estimate (80% of best value)
        conservative_value = best_value_per_point * 0.8
        
        return points * conservative_value
    
    def _value_points_aspirational(
        self,
        points: float,
        reward_unit: str,
        redemption_paths: List[RedemptionPath],
        user_profile: UserProfile,
    ) -> float:
        """
        Value points at aspirational redemption rate.
        
        Returns value in ₹.
        """
        if not redemption_paths:
            # Default: 1 point = ₹0.50 (aspirational)
            return points * 0.50
        
        # Find best redemption path
        best_value_per_point = max(
            path.value_per_point_inr for path in redemption_paths
        )
        
        return points * best_value_per_point
    
    def _estimate_point_value(self, card: ExtractedCardFacts) -> float:
        """Estimate average point value for a card."""
        if not card.redemption_paths:
            return 0.25  # Default
        
        avg_value = sum(
            path.value_per_point_inr for path in card.redemption_paths
        ) / len(card.redemption_paths)
        
        return avg_value
    
    def _value_milestone_benefit(self, milestone: Milestone) -> float:
        """
        Value a milestone benefit in ₹.
        """
        # Simplified valuation based on benefit category
        benefit_values = {
            "bonus_points": 500.0,
            "voucher": 1000.0,
            "fee_waiver": 1500.0,
            "lounge_access": 500.0,
            "upgrade": 2000.0,
            "cashback": 1000.0,
            "insurance": 500.0,
            "other": 500.0,
        }
        
        return benefit_values.get(milestone.benefit_category, 500.0)
    
    def _estimate_milestone_reach_probability(
        self,
        current_progress: float,
        threshold: float,
        user_profile: UserProfile,
    ) -> float:
        """
        Estimate probability of reaching a milestone.
        """
        if current_progress >= threshold:
            return 1.0
        
        # Simple model: probability decreases with distance to threshold
        progress_ratio = current_progress / threshold
        
        # Sigmoid function for smooth probability
        probability = 1.0 / (1.0 + math.exp(-5 * (progress_ratio - 0.5)))
        
        return probability
    
    def _estimate_redemption_likelihood(
        self,
        card: ExtractedCardFacts,
        user_profile: UserProfile,
    ) -> float:
        """
        Estimate likelihood of actually redeeming points.
        """
        # Base likelihood
        likelihood = 0.7
        
        # Increase for travel cards if user travels
        if user_profile.annual_flights > 0:
            likelihood = min(1.0, likelihood + 0.2)
        
        # Decrease if user has low certainty preference
        likelihood *= user_profile.certainty_preference
        
        return likelihood
    
    def _check_hard_constraints(
        self,
        card: ExtractedCardFacts,
        user_profile: UserProfile,
        transaction: TransactionContext,
    ) -> Tuple[bool, List[str]]:
        """
        Check hard constraints that disqualify a card.
        
        Returns (is_eligible, violations).
        """
        violations = []
        
        # Check if card is active
        if card.card_status != "active":
            violations.append(f"Card status is {card.card_status}, not active")
        
        # Check utilization limit (if user would exceed 80% utilization)
        if user_profile.total_credit_limit_inr:
            projected_utilization = (
                (user_profile.current_utilization_pct / 100.0) * 
                user_profile.total_credit_limit_inr +
                transaction.amount_inr
            ) / user_profile.total_credit_limit_inr
            
            if projected_utilization > 0.8:
                violations.append(
                    f"Transaction would push utilization to {projected_utilization*100:.1f}%"
                )
        
        is_eligible = len(violations) == 0
        return is_eligible, violations
    
    def _check_soft_constraints(
        self,
        card: ExtractedCardFacts,
        user_profile: UserProfile,
        transaction: TransactionContext,
    ) -> List[str]:
        """
        Check soft constraints that generate warnings.
        
        Returns list of warnings.
        """
        warnings = []
        
        # Warn if user has high utilization
        if user_profile.current_utilization_pct > 60:
            warnings.append(
                f"Current utilization is {user_profile.current_utilization_pct:.1f}%"
            )
        
        # Warn if transaction is large relative to income
        if user_profile.monthly_income_inr:
            if transaction.amount_inr > user_profile.monthly_income_inr * 0.3:
                warnings.append(
                    "Transaction is >30% of monthly income"
                )
        
        return warnings
    
    def _generate_explanation(
        self,
        score: UtilityScore,
        transaction: TransactionContext,
        user_profile: UserProfile,
    ) -> Tuple[str, List[str]]:
        """
        Generate human-readable explanation for recommendation.
        
        Returns (primary_reason, secondary_reasons).
        """
        breakdown = score.breakdown
        
        # Find dominant utility component
        components = {
            "immediate rewards": breakdown.R_immediate_reward,
            "milestone progress": breakdown.M_milestone_progression,
            "liquidity preservation": breakdown.L_liquidity_preservation,
            "future redemption value": breakdown.F_future_redemption,
            "offer stacking": breakdown.O_offer_stacking,
        }
        
        # Sort by value
        sorted_components = sorted(
            components.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Primary reason is the dominant component
        primary_component, primary_value = sorted_components[0]
        primary_reason = (
            f"Best {primary_component} (₹{primary_value:.2f}) "
            f"for {transaction.category} spend"
        )
        
        # Secondary reasons
        secondary_reasons = []
        for component, value in sorted_components[1:3]:
            if value > 10.0:  # Only mention significant components
                secondary_reasons.append(
                    f"Good {component} (₹{value:.2f})"
                )
        
        # Add effective return
        secondary_reasons.append(
            f"Effective return: {score.effective_return_pct:.2f}%"
        )
        
        return primary_reason, secondary_reasons
    
    def _compute_confidence(
        self,
        score: UtilityScore,
        user_profile: UserProfile,
    ) -> float:
        """
        Compute confidence score for recommendation.
        """
        confidence = 1.0
        
        # Reduce confidence if there are soft warnings
        confidence *= (0.9 ** len(score.soft_warnings))
        
        # Reduce confidence if user has low payment history
        confidence *= user_profile.payment_history_score
        
        # Reduce confidence if utility is low
        if score.utility_inr < 50.0:
            confidence *= 0.8
        
        return max(0.0, min(1.0, confidence))


# Made with Bob