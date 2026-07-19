"""
Recommendation Ranker.

Ranks cards by utility score and constraint satisfaction.
"""

from dataclasses import dataclass
from typing import Iterable, Optional
from ..optimization.utility import UtilityBreakdown
from ..extraction.fact_schema import ExtractedCardFacts
from ..classification import (
    CardCategory,
    FeeTier,
    acceptable_fee_tiers,
)


@dataclass
class RankedRecommendation:
    card_id: str
    card_name: str
    utility_score: float
    utility_breakdown: UtilityBreakdown
    constraint_result: dict
    rank: int


@dataclass
class RankingResult:
    recommendations: list[RankedRecommendation]

    @property
    def top_recommendation(self) -> RankedRecommendation | None:
        return self.recommendations[0] if self.recommendations else None


class RecommendationRanker:
    """Rank cards by utility and constraints.

    Per the tiering guidelines, ranking is a filter-then-rank process:
    candidates are first narrowed to the user's target category and acceptable
    fee tiers, so a Tier 2 card is never compared head-to-head against a Tier 5
    card as if they served the same audience. Only then are the survivors ranked
    by utility.
    """

    def filter_candidates(
        self,
        all_facts: dict[str, ExtractedCardFacts],
        category: Optional[CardCategory] = None,
        max_fee_tier: Optional[FeeTier] = None,
        acceptable_tiers: Optional[Iterable[FeeTier]] = None,
    ) -> dict[str, ExtractedCardFacts]:
        """
        Narrow candidates to a target category and acceptable fee tiers.

        Args:
            all_facts: card_id -> facts for every candidate.
            category: keep only cards whose primary category matches (if given).
            max_fee_tier: keep cards at or below this fee tier (if given).
            acceptable_tiers: explicit set of acceptable tiers; overrides
                ``max_fee_tier`` when provided.

        Returns:
            Filtered mapping of card_id -> facts.
        """
        if acceptable_tiers is not None:
            tier_values = {
                (t.value if isinstance(t, FeeTier) else str(t)) for t in acceptable_tiers
            }
        elif max_fee_tier is not None:
            tier_values = {t.value for t in acceptable_fee_tiers(max_fee_tier)}
        else:
            tier_values = None

        category_value = None
        if category is not None:
            category_value = category.value if isinstance(category, CardCategory) else str(category)

        filtered: dict[str, ExtractedCardFacts] = {}
        for card_id, facts in all_facts.items():
            if category_value is not None:
                facts_category = getattr(facts, "category", None) or getattr(facts, "primary_category", None)
                fc_value = getattr(facts_category, "value", facts_category)
                if fc_value != category_value:
                    continue
            if tier_values is not None:
                ft = getattr(facts, "fee_tier", None)
                ft_value = getattr(ft, "value", ft)
                if ft_value not in tier_values:
                    continue
            filtered[card_id] = facts
        return filtered

    def rank_from_utilities(
        self,
        utilities: dict[str, UtilityBreakdown],
        constraints: dict[str, dict],
        all_facts: dict[str, ExtractedCardFacts],
        category: Optional[CardCategory] = None,
        max_fee_tier: Optional[FeeTier] = None,
        acceptable_tiers: Optional[Iterable[FeeTier]] = None,
    ) -> RankingResult:
        """
        Rank cards by utility score, penalizing constraint violations.

        When ``category``/``max_fee_tier``/``acceptable_tiers`` are supplied,
        candidates are filtered by category and fee tier before ranking so that
        only comparable cards compete against each other.
        """
        if category is not None or max_fee_tier is not None or acceptable_tiers is not None:
            all_facts = self.filter_candidates(
                all_facts,
                category=category,
                max_fee_tier=max_fee_tier,
                acceptable_tiers=acceptable_tiers,
            )

        scored_cards = []

        for card_id, utility in utilities.items():
            if card_id not in all_facts:
                # Card was filtered out by category/fee-tier constraints.
                continue
            constraint = constraints.get(card_id, {"passes": True, "violations": []})
            facts = all_facts[card_id]
            
            # Apply constraint penalty
            final_score = utility.total
            if not constraint["passes"]:
                penalty = len(constraint["violations"]) * 0.5
                final_score -= penalty
            
            scored_cards.append({
                "card_id": card_id,
                "card_name": facts.card_name,
                "score": final_score,
                "utility": utility,
                "constraint": constraint,
            })
        
        # Sort by score descending
        scored_cards.sort(key=lambda x: x["score"], reverse=True)
        
        # Build ranked recommendations
        recommendations = []
        for rank, card in enumerate(scored_cards, 1):
            recommendations.append(RankedRecommendation(
                card_id=card["card_id"],
                card_name=card["card_name"],
                utility_score=card["score"],
                utility_breakdown=card["utility"],
                constraint_result=card["constraint"],
                rank=rank,
            ))
        
        return RankingResult(recommendations=recommendations)

# Made with Bob
