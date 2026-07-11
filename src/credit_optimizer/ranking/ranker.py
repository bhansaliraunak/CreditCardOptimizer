"""
Recommendation Ranker.

Ranks cards by utility score and constraint satisfaction.
"""

from dataclasses import dataclass
from ..optimization.utility import UtilityBreakdown
from ..extraction.fact_schema import ExtractedCardFacts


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
    """Rank cards by utility and constraints."""
    
    def rank_from_utilities(
        self,
        utilities: dict[str, UtilityBreakdown],
        constraints: dict[str, dict],
        all_facts: dict[str, ExtractedCardFacts],
    ) -> RankingResult:
        """
        Rank cards by utility score, penalizing constraint violations.
        """
        scored_cards = []
        
        for card_id, utility in utilities.items():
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
