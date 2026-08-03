"""
Grounded Explanation Generator.

Uses LLM to generate natural language explanations that cite specific facts
from the retrieved knowledge base.
"""

from ..config import settings
from ..conversation.intent_extractor import ExtractedIntent
from ..ranking.ranker import RankingResult
from ..extraction.fact_schema import ExtractedCardFacts
from ..llm.base import get_llm


EXPLANATION_SYSTEM_PROMPT = """
You are a credit card advisor. Generate a recommendation explanation using ONLY the facts provided below.

CRITICAL RULES:
1. Use ONLY the information provided in the "Card facts" section.
2. Do NOT mention or compare with any credit card that is not included in the provided facts.
3. Do NOT make up, infer, or assume any features, benefits, eligibility, exclusions, or limitations that are not explicitly stated.
4. Support the recommendation with specific facts from the provided data (such as earn rates, fees, redemption values, milestones, or other provided details).
5. Explain *why* the recommended card matches the user's query by connecting the relevant card facts to the user's stated needs.
6. Mention only the facts that are relevant to the user's query. Do not list every available card feature.
7. Do not describe a feature as a benefit unless the provided facts directly support that conclusion. Avoid generic marketing language or exaggerated claims.
8. If the provided facts are insufficient to fully answer the user's query, explicitly state that the available information is insufficient rather than making assumptions.
9. Write in clear, natural language. Avoid fixed templates, repetitive openings, and predictable paragraph structures. Vary sentence structure while remaining factual.
10. Keep the explanation concise (2–3 paragraphs maximum).
11. Use the ₹ symbol for Indian Rupees.
12. Return only the recommendation explanation. Do not include headings, bullet points, or meta commentary.

If the provided facts don't match the user's query well, acknowledge this honestly.
""".strip()


class GroundedExplanationGenerator:
    """Generate explanations grounded in retrieved facts."""
    
    def __init__(self):
        self._llm = get_llm(settings.llm_provider)
    
    async def generate(
        self,
        user_prompt: str,
        intent: ExtractedIntent,
        ranking: RankingResult,
        all_facts: dict[str, ExtractedCardFacts],
        has_recent_update: bool,
    ) -> str:
        """
        Generate a grounded explanation for the recommendation.
        """
        if not ranking.top_recommendation:
            return "I couldn't find sufficient information to make a recommendation. Please ensure card documents have been ingested."
        
        top = ranking.top_recommendation
        top_facts = all_facts[top.card_id]
        
        # Build context for LLM
        context_parts = [
            f"User asked: {user_prompt}",
            f"\nTop recommendation: {top.card_name}",
            f"Utility score: {top.utility_score:.2f}",
            f"\nCard facts:",
        ]

        # Add earn rates
        if top_facts.earn_rates:
            context_parts.append("Earn rates:")
            for rate in top_facts.earn_rates[:3]:
                context_parts.append(
                    f"  - {rate.category}: {rate.points_per_100_inr} {rate.reward_unit} per ₹100"
                )

        # Add redemption values — guard against empty list and zero-value paths
        if top_facts.redemption_values:
            positive_paths = [r for r in top_facts.redemption_values if r.value_per_point_inr > 0]
            if positive_paths:
                best_redemption = max(positive_paths, key=lambda r: r.value_per_point_inr)
                context_parts.append(
                    f"\nBest redemption: {best_redemption.path_description}"
                    f" at ₹{best_redemption.value_per_point_inr:.2f} per point"
                )

        # Add milestones
        if top_facts.milestones:
            context_parts.append("\nMilestones:")
            for milestone in top_facts.milestones[:2]:
                context_parts.append(
                    f"  - Spend ₹{milestone.threshold_inr:,}: {milestone.benefit_description}"
                )

        # Add fee — only render when a non-zero value is known
        if top_facts.annual_fee_inr:
            context_parts.append(f"\nAnnual fee: ₹{int(top_facts.annual_fee_inr):,}")
        else:
            context_parts.append("\nAnnual fee: not extracted")

        # Add update warning
        if has_recent_update:
            context_parts.append(
                "\n⚠️ Recent policy update detected — recommendation reflects current rates"
            )

        # Add utility breakdown
        breakdown = top.utility_breakdown
        context_parts.append("\nUtility breakdown:")
        context_parts.append(f"  - Reward value: {breakdown.reward_value:.1f}")
        context_parts.append(f"  - Milestone value: {breakdown.milestone_value:.1f}")
        context_parts.append(f"  - Fee impact: {breakdown.fee_impact:.1f}")
        
        context = "\n".join(context_parts)
        
        # Generate explanation
        explanation = await self._llm.generate(
            system=EXPLANATION_SYSTEM_PROMPT,
            prompt=context,
            max_tokens=1000,
        )
        explanation = explanation.strip()
        
        # Add comparison if multiple cards
        if len(ranking.recommendations) > 1:
            second = ranking.recommendations[1]
            explanation += f"\n\n*Alternative: {second.card_name} (utility score: {second.utility_score:.2f})*"
        
        return explanation

# Made with Bob
