"""
Response Formatter

Formats reasoning results into grounded, citation-rich natural language responses.
Handles conflict surfacing, knowledge gap acknowledgment, and confidence scoring.
"""

from typing import List, Dict, Optional
from datetime import datetime

from ..reasoning.models import ReasoningResult, QueryType
from ..extraction.models import ExtractedCardFacts
from ..retrieval.models import RetrievalResult, ConflictInfo


class Citation:
    """Source citation for a factual claim."""
    
    def __init__(
        self,
        source_type: str,
        card_name: str,
        effective_date: str,
        authority_tier: int,
        chunk_id: str,
    ):
        self.source_type = source_type
        self.card_name = card_name
        self.effective_date = effective_date
        self.authority_tier = authority_tier
        self.chunk_id = chunk_id
    
    def format(self) -> str:
        """Format citation for display."""
        return f"[{self.source_type} - {self.card_name}, effective {self.effective_date}, Tier {self.authority_tier}]"


class ResponseFormatter:
    """
    Formats reasoning results into user-facing responses.
    
    Ensures all responses are:
    - Grounded in retrieved facts
    - Properly cited
    - Transparent about conflicts and gaps
    - Confidence-scored
    """
    
    def format_response(
        self,
        result: ReasoningResult,
        card_facts: Optional[Dict[str, ExtractedCardFacts]] = None,
        retrieval_results: Optional[Dict[str, RetrievalResult]] = None,
    ) -> str:
        """
        Format a complete response from reasoning result.
        
        Args:
            result: Reasoning result from orchestrator
            card_facts: Extracted facts for cards (optional)
            retrieval_results: Retrieval results for cards (optional)
            
        Returns:
            Formatted response string
        """
        if not result.success:
            return self._format_error_response(result)

        if result.disambiguation_needed:
            return self._format_disambiguation_response(result)

        # Broad "help me choose" query: ask clarifying questions before recommending.
        if result.clarifying_questions_needed:
            return self._format_clarifying_response(result)

        # Route to appropriate formatter based on query type
        if result.query_type == QueryType.TRANSACTION_OPTIMIZATION:
            return self._format_transaction_response(result, card_facts, retrieval_results)

        elif result.query_type == QueryType.CARD_COMPARISON:
            return self._format_comparison_response(result, card_facts)

        elif result.query_type == QueryType.MILESTONE_ADVICE:
            return self._format_milestone_response(result)

        elif result.query_type in (QueryType.ACQUISITION, QueryType.BROAD_RECOMMENDATION):
            return self._format_acquisition_response(result, card_facts)
        
        elif result.query_type == QueryType.REDEMPTION:
            return self._format_redemption_response(result)
        
        elif result.query_type == QueryType.DEVALUATION_IMPACT:
            return self._format_devaluation_response(result)
        
        elif result.query_type == QueryType.GENERAL_STRATEGY:
            return self._format_strategy_response(result)
        
        else:
            return result.explanation or "Unable to generate response."
    
    def _format_transaction_response(
        self,
        result: ReasoningResult,
        card_facts: Optional[Dict[str, ExtractedCardFacts]],
        retrieval_results: Optional[Dict[str, RetrievalResult]],
    ) -> str:
        """Format response for transaction optimization."""
        lines = []
        
        # Primary recommendation
        lines.append(f"**Recommended Card: {result.top_card_name}**")
        lines.append("")
        
        if result.top_card_utility_inr:
            lines.append(f"Expected value: ₹{result.top_card_utility_inr:.2f}")
        
        # Main explanation
        if result.explanation:
            lines.append("")
            lines.append(result.explanation)
        
        # Alternative cards
        if result.alternative_cards:
            lines.append("")
            lines.append("**Alternatives:**")
            for alt in result.alternative_cards[:2]:  # Top 2 alternatives
                utility_diff = result.top_card_utility_inr - alt.get("utility_inr", 0)
                lines.append(
                    f"- {alt['card_name']}: ₹{utility_diff:.2f} less value"
                )
        
        # Update flagging
        if result.has_recent_update:
            lines.append("")
            lines.append("⚠️ **Recent Update Detected**")
            lines.append(
                "This recommendation reflects recent policy changes. "
                "Verify current terms with the issuer."
            )
        
        # Warnings
        if result.warnings:
            lines.append("")
            lines.append("**Considerations:**")
            for warning in result.warnings:
                lines.append(f"- {warning}")
        
        # Conflict surface (if available)
        if retrieval_results and result.top_card_id in retrieval_results:
            retrieval = retrieval_results[result.top_card_id]
            if retrieval.conflicts:
                lines.append("")
                lines.append(self._format_conflicts(retrieval.conflicts))
        
        # Knowledge gap acknowledgment
        if card_facts and result.top_card_id in card_facts:
            facts = card_facts[result.top_card_id]
            gap_message = self._check_knowledge_gaps(facts)
            if gap_message:
                lines.append("")
                lines.append(gap_message)
        
        # Citations
        if result.source_citations:
            lines.append("")
            lines.append(self._format_citations(result.source_citations, card_facts))
        
        # Confidence
        lines.append("")
        lines.append(self._format_confidence(result.confidence_score))
        
        return "\n".join(lines)
    
    def _format_comparison_response(
        self,
        result: ReasoningResult,
        card_facts: Optional[Dict[str, ExtractedCardFacts]],
    ) -> str:
        """Format response for card comparison."""
        lines = ["**Card Comparison**", ""]
        
        if result.comparison_table:
            for card_id, data in result.comparison_table.items():
                lines.append(f"### {data['card_name']}")
                lines.append(f"- Utility: ₹{data['utility_inr']:.2f}")
                lines.append(f"- Effective return: {data['effective_return_pct']:.2f}%")
                lines.append(f"- Annual fee: ₹{data['annual_fee_inr']:,.0f}")
                
                if data.get('has_recent_update'):
                    lines.append("- ⚠️ Recent policy update")
                
                lines.append("")
        
        if result.explanation:
            lines.append(result.explanation)
        
        return "\n".join(lines)
    
    def _format_milestone_response(self, result: ReasoningResult) -> str:
        """Format response for milestone advice."""
        lines = ["**Milestone Progress**", ""]
        
        if result.milestone_progress:
            progress = result.milestone_progress
            lines.append(f"Card: {progress.get('card_name', 'Unknown')}")
            
            if progress.get('current_spend_inr'):
                lines.append(f"Current spend: ₹{progress['current_spend_inr']:,.0f}")
            
            lines.append("")
            
            if progress.get('milestones'):
                for m in progress['milestones']:
                    lines.append(f"**Milestone: ₹{m['threshold_inr']:,.0f}**")
                    lines.append(f"- Benefit: {m['benefit']}")
                    lines.append(f"- Remaining: ₹{m['remaining_inr']:,.0f}")
                    lines.append(f"- {m['recommendation']}")
                    lines.append("")
        
        if result.explanation:
            lines.append(result.explanation)
        
        return "\n".join(lines)
    
    def _format_acquisition_response(
        self,
        result: ReasoningResult,
        card_facts: Optional[Dict[str, ExtractedCardFacts]],
    ) -> str:
        """Format response for acquisition recommendation."""
        lines = ["**Card Acquisition Recommendation**", ""]

        if result.top_card_name:
            lines.append(f"**Recommended: {result.top_card_name}**")

            if result.top_card_utility_inr:
                lines.append(f"Expected value: ₹{result.top_card_utility_inr:.2f} per typical transaction")

            # Structured card details per the guidelines' Output Format section.
            details = self._format_card_details(
                result.top_card_id, card_facts, why=result.explanation
            )
            if details:
                lines.append("")
                lines.append(details)

        if result.explanation:
            lines.append("")
            lines.append(result.explanation)

        if result.alternative_cards:
            lines.append("")
            lines.append("**Other Options:**")
            for alt in result.alternative_cards[:3]:
                lines.append(f"- {alt['card_name']}: ₹{alt['utility_inr']:.2f}")

        return "\n".join(lines)

    def _format_clarifying_response(self, result: ReasoningResult) -> str:
        """Format a clarifying-questions prompt for a broad recommendation query."""
        lines = []

        if result.explanation:
            lines.append(result.explanation)
        else:
            lines.append(
                "To recommend the right card I need a little more about you. "
                "Could you share the following?"
            )
            lines.append("")
            for i, question in enumerate(result.clarifying_questions, 1):
                lines.append(f"{i}. {question}")

        return "\n".join(lines)

    def _format_card_details(
        self,
        card_id: Optional[str],
        card_facts: Optional[Dict[str, ExtractedCardFacts]],
        why: str = "",
    ) -> Optional[str]:
        """
        Render the required output fields for a recommended card.

        Per the guidelines, every recommended card must surface: Card Name,
        Category, Fee Tier, Joining Fee, Annual Fee, Fee Waiver Criteria (if
        applicable), Key Benefits, Ideal User Profile, and Why it matches.
        """
        if not card_id or not card_facts or card_id not in card_facts:
            return None

        facts = card_facts[card_id]
        lines: List[str] = ["**Card Details**"]
        lines.append(f"- Card Name: {facts.card_name}")
        lines.append(f"- Category: {facts.category.label}")
        lines.append(f"- Fee Tier: {facts.fee_tier.label} ({facts.fee_tier.fee_range_label})")

        joining = facts.joining_fee_inr or 0.0
        annual = facts.annual_fee_inr or 0.0
        lines.append(f"- Joining Fee: ₹{joining:,.0f}")
        lines.append(f"- Annual Fee: ₹{annual:,.0f}")

        if facts.fee_waiver_eligible and facts.annual_fee_waiver_condition:
            lines.append(f"- Fee Waiver Criteria: {facts.annual_fee_waiver_condition}")

        key_benefits = self._summarize_key_benefits(facts)
        if key_benefits:
            lines.append(f"- Key Benefits: {key_benefits}")

        lines.append(f"- Ideal User Profile: {self._ideal_user_profile(facts)}")

        if why:
            lines.append(f"- Why it matches: {why}")

        return "\n".join(lines)

    def _summarize_key_benefits(self, facts: ExtractedCardFacts) -> str:
        """Build a short comma-separated summary of a card's headline benefits."""
        benefits: List[str] = []

        if facts.earn_rates:
            top = max(facts.earn_rates, key=lambda er: er.points_per_100)
            benefits.append(
                f"{top.points_per_100:g} {top.reward_unit}/₹100 on {top.category}"
            )

        if facts.milestones:
            benefits.append(f"{len(facts.milestones)} spend milestone(s)")

        if facts.redemption_paths:
            best = max(facts.redemption_paths, key=lambda rp: rp.value_per_point_inr)
            benefits.append(
                f"redeem up to ₹{best.value_per_point_inr:.2f}/point"
            )

        return "; ".join(benefits)

    def _ideal_user_profile(self, facts: ExtractedCardFacts) -> str:
        """Describe the audience a card's category + fee tier targets."""
        category = facts.category.label
        tier = facts.fee_tier.label
        return f"{category} spenders comfortable with a {tier} fee tier"
    
    def _format_redemption_response(self, result: ReasoningResult) -> str:
        """Format response for redemption advice."""
        lines = ["**Redemption Analysis**", ""]
        
        if result.redemption_analysis:
            analysis = result.redemption_analysis
            lines.append(f"Card: {analysis.get('card_name', 'Unknown')}")
            lines.append("")
            
            if analysis.get('redemption_paths'):
                lines.append("**Redemption Options:**")
                for path in analysis['redemption_paths']:
                    lines.append(f"\n**{path['path']}** ({path['recommendation']})")
                    lines.append(f"- Value: ₹{path['value_per_point_inr']:.2f} per point")
                    lines.append(f"- Minimum: {path['minimum_points']:,} points")
        
        if result.explanation:
            lines.append("")
            lines.append(result.explanation)
        
        return "\n".join(lines)
    
    def _format_devaluation_response(self, result: ReasoningResult) -> str:
        """Format response for devaluation impact."""
        lines = ["**Devaluation Impact Analysis**", ""]
        
        if result.devaluation_impact:
            impact = result.devaluation_impact
            lines.append(f"Card: {impact.get('card_name', 'Unknown')}")
            lines.append(f"Impact level: {impact.get('impact', 'Unknown')}")
            
            if impact.get('data_freshness'):
                lines.append(f"Data as of: {impact['data_freshness']}")
            
            lines.append("")
        
        if result.explanation:
            lines.append(result.explanation)
        
        if result.has_recent_update:
            lines.append("")
            lines.append("⚠️ Recent policy changes detected in our knowledge base.")
        
        return "\n".join(lines)
    
    def _format_strategy_response(self, result: ReasoningResult) -> str:
        """Format response for general strategy."""
        lines = ["**Portfolio Strategy Assessment**", ""]
        
        if result.portfolio_assessment:
            assessment = result.portfolio_assessment
            lines.append(f"Total cards: {assessment.get('total_cards', 0)}")
            lines.append(f"Total annual fees: ₹{assessment.get('total_annual_fees', 0):,.0f}")
            lines.append("")
            
            if assessment.get('analyzed_cards'):
                lines.append("**Your Cards:**")
                for card in assessment['analyzed_cards']:
                    lines.append(f"\n**{card['card_name']}**")
                    lines.append(f"- Annual fee: ₹{card['annual_fee_inr']:,.0f}")
                    lines.append(f"- Earn categories: {card['earn_rate_count']}")
                    lines.append(f"- Milestones: {card['milestone_count']}")
        
        if result.explanation:
            lines.append("")
            lines.append(result.explanation)
        
        return "\n".join(lines)
    
    def _format_error_response(self, result: ReasoningResult) -> str:
        """Format error response."""
        lines = ["**Unable to Process Request**", ""]
        
        if result.error_message:
            lines.append(result.error_message)
        
        if result.error_type:
            lines.append(f"\nError type: {result.error_type}")
        
        return "\n".join(lines)
    
    def _format_disambiguation_response(self, result: ReasoningResult) -> str:
        """Format disambiguation request."""
        lines = []
        
        if result.explanation:
            lines.append(result.explanation)
        
        if result.disambiguation_options:
            lines.append("")
            lines.append("**Options:**")
            for i, option in enumerate(result.disambiguation_options, 1):
                lines.append(f"{i}. {option}")
        
        return "\n".join(lines)
    
    def _format_conflicts(self, conflicts: List[ConflictInfo]) -> str:
        """Format conflict information."""
        lines = ["**⚠️ Source Conflicts Detected**", ""]
        
        for conflict in conflicts[:2]:  # Show top 2 conflicts
            lines.append(f"**{conflict.fact_type}:**")
            lines.append(
                f"- Higher authority source (Tier {conflict.primary_authority}): "
                f"{conflict.primary_value}"
            )
            lines.append(
                f"- Lower authority source (Tier {conflict.conflicting_authority}): "
                f"{conflict.conflicting_value}"
            )
            lines.append("")
            lines.append(
                "The higher authority source governs actual card behavior."
            )
            lines.append("")
        
        return "\n".join(lines)
    
    def _check_knowledge_gaps(self, facts: ExtractedCardFacts) -> Optional[str]:
        """Check for knowledge gaps and generate acknowledgment."""
        gaps = []
        
        if not facts.earn_rates:
            gaps.append("earn rates")
        
        if not facts.redemption_paths:
            gaps.append("redemption options")
        
        if not facts.milestones:
            gaps.append("milestone benefits")
        
        if facts.annual_fee_inr == 0:
            gaps.append("fee structure")
        
        if not gaps:
            return None
        
        gap_list = ", ".join(gaps)
        return f"""**⚠️ Limited Information**

Some information was not available: {gap_list}.
Please verify these details directly with the card issuer."""
    
    def _format_citations(
        self,
        chunk_ids: List[str],
        card_facts: Optional[Dict[str, ExtractedCardFacts]],
    ) -> str:
        """Format source citations."""
        lines = ["**Sources:**"]
        
        # Group by card
        if card_facts:
            for card_id, facts in card_facts.items():
                relevant_chunks = [
                    cid for cid in chunk_ids
                    if cid in facts.source_chunk_ids
                ]
                
                if relevant_chunks:
                    lines.append(
                        f"- {facts.card_name}: {len(relevant_chunks)} source(s), "
                        f"data as of {facts.data_freshness_date}"
                    )
        else:
            lines.append(f"- {len(chunk_ids)} source document(s)")
        
        return "\n".join(lines)
    
    def _format_confidence(self, confidence: float) -> str:
        """Format confidence score."""
        if confidence >= 0.8:
            level = "High"
            explanation = "Strong data coverage and authority"
        elif confidence >= 0.5:
            level = "Medium"
            explanation = "Adequate data, some gaps or conflicts"
        else:
            level = "Low"
            explanation = "Limited data or significant conflicts"
        
        return f"**Confidence: {level}** ({explanation})"


# Made with Bob