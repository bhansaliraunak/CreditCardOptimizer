"""
Reasoning Orchestrator  [UNUSED — NOT WIRED INTO CLI]

This module is a complete, independently-designed reasoning pipeline that was
built in parallel with reasoning/engine.py. It is NOT used by the live call
graph (cli.py → engine.py). No code path from cli.py instantiates this class.

Differences from the live engine.py path:
- Uses extraction.extractor.FactExtractor  (requires explicit llm_provider arg)
  instead of extraction.fact_extractor.FactExtractor (self-initialising, async).
- Uses extraction.models.ExtractedCardFacts
  instead of extraction.fact_schema.ExtractedCardFacts (used by utility.py).
- Uses optimization.optimizer.OptimizationEngine (9-component full utility fn)
  instead of optimization.utility.RetrievalBasedUtilityCalculator (live path).
- Uses optimization.models.UtilityBreakdown (Pydantic, .total_utility)
  instead of optimization.utility.UtilityBreakdown (dataclass, .total).

Do NOT import from this module in new code. Refer to reasoning/engine.py for
the canonical pipeline.
"""

from typing import Any, List, Dict, Optional, Tuple
import logging

from ..registry.store import RegistryStore
from ..retrieval.retriever import RetrievalEngine
from ..extraction.extractor import FactExtractor
from ..extraction.models import ExtractedCardFacts
from ..optimization.optimizer import OptimizationEngine
from ..optimization.models import (
    TransactionContext,
    UserProfile,
    CardRecommendation,
    Persona,
)
from .models import (
    QueryIntent,
    QueryType,
    ReasoningContext,
    ReasoningResult,
)

logger = logging.getLogger(__name__)


class ReasoningOrchestrator:
    """
    Orchestrates the complete reasoning pipeline.
    
    Routes queries to appropriate handlers, coordinates retrieval,
    extraction, optimization, and result formatting.
    """
    
    def __init__(
        self,
        registry_store: RegistryStore,
        retrieval_engine: RetrievalEngine,
        fact_extractor: FactExtractor,
        optimization_engine: OptimizationEngine,
    ):
        """
        Initialize orchestrator with required components.
        
        Args:
            registry_store: Registry for card metadata
            retrieval_engine: Retrieval engine for fetching chunks
            fact_extractor: Fact extraction engine
            optimization_engine: Optimization engine for utility computation
        """
        self.registry = registry_store
        self.retriever = retrieval_engine
        self.extractor = fact_extractor
        self.optimizer = optimization_engine
    
    async def process(
        self,
        context: ReasoningContext,
    ) -> ReasoningResult:
        """
        Process a reasoning request.
        
        Routes to appropriate handler based on query type.
        
        Args:
            context: Complete reasoning context
            
        Returns:
            Reasoning result with recommendations and explanations
        """
        query_type = context.query_intent.query_type
        
        logger.info(
            f"Processing query type: {query_type}",
            extra={
                "user_id": context.user_id,
                "session_id": context.session_id,
                "turn": context.turn_number,
            }
        )
        
        try:
            # Route to appropriate handler
            if query_type == QueryType.TRANSACTION_OPTIMIZATION:
                return await self._handle_transaction_optimization(context)
            
            elif query_type == QueryType.CARD_COMPARISON:
                return await self._handle_card_comparison(context)
            
            elif query_type == QueryType.MILESTONE_ADVICE:
                return await self._handle_milestone_advice(context)
            
            elif query_type == QueryType.ACQUISITION:
                return await self._handle_acquisition(context)
            
            elif query_type == QueryType.REDEMPTION:
                return await self._handle_redemption(context)
            
            elif query_type == QueryType.DEVALUATION_IMPACT:
                return await self._handle_devaluation_impact(context)
            
            elif query_type == QueryType.GENERAL_STRATEGY:
                return await self._handle_general_strategy(context)

            elif query_type == QueryType.BROAD_RECOMMENDATION:
                return await self._handle_broad_recommendation(context)

            else:
                return self._create_error_result(
                    query_type=query_type,
                    error_message="Unknown or unsupported query type",
                    error_type="unsupported_query_type",
                )
        
        except Exception as e:
            logger.exception("Error processing query", exc_info=e)
            return self._create_error_result(
                query_type=query_type,
                error_message=f"Internal error: {str(e)}",
                error_type="internal_error",
            )
    
    # ========================================================================
    # QUERY TYPE HANDLERS
    # ========================================================================
    
    async def _handle_transaction_optimization(
        self,
        context: ReasoningContext,
    ) -> ReasoningResult:
        """
        Handle transaction optimization query.
        
        User wants to know which card to use for a specific purchase.
        """
        intent = context.query_intent
        
        # Validate transaction context
        if not intent.transaction_amount_inr:
            return self._create_disambiguation_result(
                query_type=QueryType.TRANSACTION_OPTIMIZATION,
                message="Please specify the transaction amount",
                options=[
                    "Small purchase (under ₹1,000)",
                    "Medium purchase (₹1,000 - ₹10,000)",
                    "Large purchase (over ₹10,000)",
                ],
            )
        
        # Resolve candidate cards
        candidate_card_ids = await self._resolve_candidate_cards(context)
        
        if not candidate_card_ids:
            return self._create_error_result(
                query_type=QueryType.TRANSACTION_OPTIMIZATION,
                error_message="No eligible cards found for this transaction",
                error_type="no_candidates",
            )
        
        # Build transaction context
        transaction = TransactionContext(
            amount_inr=intent.transaction_amount_inr,
            merchant=intent.merchant or "Unknown",
            category=intent.category or "general",
            is_online=True,  # Default assumption
        )
        
        # Build user profile
        user_profile = self._build_user_profile(context)
        
        # Retrieve and extract facts for each candidate
        candidate_facts: List[ExtractedCardFacts] = []
        all_citations: List[str] = []
        has_recent_update = False
        
        for card_id in candidate_card_ids:
            # Retrieve chunks for this card
            retrieval_result = self.retriever.retrieve(
                card_id=card_id,
                query_text=f"{intent.category or 'general'} spend rewards",
                collections=["card_facts", "card_updates", "card_milestones", "merchant_offers"],
            )
            
            if not retrieval_result.chunks:
                logger.warning(f"No chunks found for card: {card_id}")
                continue
            
            # Extract facts
            facts = self.extractor.extract(retrieval_result)
            candidate_facts.append(facts)
            
            # Track citations and updates
            all_citations.extend(facts.source_chunk_ids)
            if facts.has_recent_update:
                has_recent_update = True
        
        if not candidate_facts:
            return self._create_error_result(
                query_type=QueryType.TRANSACTION_OPTIMIZATION,
                error_message="Could not extract facts for any candidate cards",
                error_type="extraction_failed",
            )
        
        # Optimize
        recommendations = self.optimizer.optimize(
            transaction=transaction,
            user_profile=user_profile,
            candidate_cards=candidate_facts,
        )
        
        if not recommendations:
            return self._create_error_result(
                query_type=QueryType.TRANSACTION_OPTIMIZATION,
                error_message="No eligible recommendations after optimization",
                error_type="no_recommendations",
            )
        
        # Format result
        top_rec = recommendations[0]
        
        return ReasoningResult(
            query_type=QueryType.TRANSACTION_OPTIMIZATION,
            success=True,
            top_card_id=top_rec.card_id,
            top_card_name=top_rec.card_name,
            top_card_utility_inr=top_rec.utility_score.utility_inr,
            alternative_cards=[
                {
                    "card_id": rec.card_id,
                    "card_name": rec.card_name,
                    "utility_inr": rec.utility_score.utility_inr,
                    "rank": rec.rank,
                }
                for rec in recommendations[1:4]  # Top 3 alternatives
            ],
            explanation=self._format_transaction_explanation(
                top_rec, transaction, recommendations[1:4]
            ),
            source_citations=list(set(all_citations)),
            has_recent_update=has_recent_update,
            confidence_score=top_rec.confidence_score,
            warnings=top_rec.utility_score.soft_warnings,
        )
    
    async def _handle_card_comparison(
        self,
        context: ReasoningContext,
    ) -> ReasoningResult:
        """
        Handle card comparison query.
        
        User wants to compare two or more specific cards.
        """
        intent = context.query_intent
        
        # Validate specific cards mentioned
        if len(intent.specific_card_ids) < 2:
            return self._create_disambiguation_result(
                query_type=QueryType.CARD_COMPARISON,
                message="Please specify at least 2 cards to compare",
                options=[
                    "Compare HDFC Millennia vs Axis Atlas",
                    "Compare all HDFC premium cards",
                    "Compare travel cards",
                ],
            )
        
        # Build user profile for comparison context
        user_profile = self._build_user_profile(context)
        
        # Retrieve and extract facts for each card
        comparison_data: Dict[str, Dict] = {}
        all_citations: List[str] = []
        
        for card_id in intent.specific_card_ids:
            # Retrieve chunks
            retrieval_result = self.retriever.retrieve(
                card_id=card_id,
                query_text="complete card details rewards fees",
                collections=["card_facts", "card_updates", "card_milestones"],
            )
            
            if not retrieval_result.chunks:
                logger.warning(f"No chunks found for card: {card_id}")
                continue
            
            # Extract facts
            facts = self.extractor.extract(retrieval_result)
            
            # Compute utility for user's typical spend pattern
            # Use average transaction from spend pattern
            avg_transaction = self._compute_average_transaction(context)
            
            transaction = TransactionContext(
                amount_inr=avg_transaction["amount"],
                merchant="Typical",
                category=avg_transaction["category"],
            )
            
            recommendations = self.optimizer.optimize(
                transaction=transaction,
                user_profile=user_profile,
                candidate_cards=[facts],
            )
            
            if recommendations:
                rec = recommendations[0]
                comparison_data[card_id] = {
                    "card_name": facts.card_name,
                    "utility_inr": rec.utility_score.utility_inr,
                    "effective_return_pct": rec.utility_score.effective_return_pct,
                    "annual_fee_inr": facts.annual_fee_inr,
                    "earn_rates": [
                        {
                            "category": er.category,
                            "points_per_100": er.points_per_100_inr,
                        }
                        for er in facts.earn_rates[:5]  # Top 5 categories
                    ],
                    "milestones": len(facts.milestones),
                    "has_recent_update": facts.has_recent_update,
                }
            
            all_citations.extend(facts.source_chunk_ids)
        
        if not comparison_data:
            return self._create_error_result(
                query_type=QueryType.CARD_COMPARISON,
                error_message="Could not retrieve data for any of the specified cards",
                error_type="no_data",
            )
        
        return ReasoningResult(
            query_type=QueryType.CARD_COMPARISON,
            success=True,
            comparison_table=comparison_data,
            explanation=self._format_comparison_explanation(comparison_data),
            source_citations=list(set(all_citations)),
            confidence_score=0.9,
        )
    
    async def _handle_milestone_advice(
        self,
        context: ReasoningContext,
    ) -> ReasoningResult:
        """
        Handle milestone advice query.
        
        User wants to know milestone progress and whether to push spending.
        """
        intent = context.query_intent
        
        if not intent.milestone_card_id:
            return self._create_disambiguation_result(
                query_type=QueryType.MILESTONE_ADVICE,
                message="Which card's milestone are you asking about?",
                options=context.held_card_ids[:5] if context.held_card_ids else [
                    "Please specify a card"
                ],
            )
        
        # Retrieve milestone-specific chunks
        retrieval_result = self.retriever.retrieve(
            card_id=intent.milestone_card_id,
            query_text="milestone spend threshold benefit",
            collections=["card_milestones", "card_facts"],
        )
        
        if not retrieval_result.chunks:
            return self._create_error_result(
                query_type=QueryType.MILESTONE_ADVICE,
                error_message=f"No milestone information found for {intent.milestone_card_id}",
                error_type="no_milestone_data",
            )
        
        # Extract facts
        facts = self.extractor.extract(retrieval_result)
        
        if not facts.milestones:
            return ReasoningResult(
                query_type=QueryType.MILESTONE_ADVICE,
                success=True,
                milestone_progress={
                    "card_name": facts.card_name,
                    "has_milestones": False,
                },
                explanation=f"{facts.card_name} does not have spend-based milestones.",
                source_citations=facts.source_chunk_ids,
                confidence_score=1.0,
            )
        
        # Analyze milestone progress
        current_spend = intent.current_spend_inr or 0.0
        milestone_analysis = []
        
        for milestone in facts.milestones:
            remaining = milestone.threshold_inr - current_spend
            is_reachable = remaining > 0 and remaining < 50000  # Within ₹50k
            
            milestone_analysis.append({
                "threshold_inr": milestone.threshold_inr,
                "benefit": milestone.benefit_description,
                "benefit_value_inr": self._estimate_milestone_value(milestone),
                "remaining_inr": max(0, remaining),
                "is_reachable": is_reachable,
                "recommendation": "Worth pushing" if is_reachable and remaining < 20000 else "Not urgent",
            })
        
        return ReasoningResult(
            query_type=QueryType.MILESTONE_ADVICE,
            success=True,
            milestone_progress={
                "card_name": facts.card_name,
                "current_spend_inr": current_spend,
                "milestones": milestone_analysis,
            },
            explanation=self._format_milestone_explanation(
                facts.card_name, current_spend, milestone_analysis
            ),
            source_citations=facts.source_chunk_ids,
            confidence_score=0.9,
        )
    
    async def _handle_acquisition(
        self,
        context: ReasoningContext,
    ) -> ReasoningResult:
        """
        Handle acquisition query.
        
        User wants to know which card to get next.
        """
        # Get all cards from registry
        all_card_ids = self.registry.get_all_card_ids()
        
        # Filter out cards user already holds
        acquisition_candidates = [
            card_id for card_id in all_card_ids
            if card_id not in context.held_card_ids
        ]
        
        if not acquisition_candidates:
            return ReasoningResult(
                query_type=QueryType.ACQUISITION,
                success=True,
                explanation="You already hold all cards in our database. Consider optimizing your existing portfolio.",
                confidence_score=1.0,
            )
        
        # Limit to top candidates based on user profile
        acquisition_candidates = acquisition_candidates[:context.max_candidates]
        
        # Build user profile
        user_profile = self._build_user_profile(context)
        
        # Evaluate each candidate for user's typical spend pattern
        avg_transaction = self._compute_average_transaction(context)
        transaction = TransactionContext(
            amount_inr=avg_transaction["amount"],
            merchant="Typical",
            category=avg_transaction["category"],
        )
        
        # Retrieve and optimize for each candidate
        candidate_recommendations = []
        
        for card_id in acquisition_candidates:
            retrieval_result = self.retriever.retrieve(
                card_id=card_id,
                query_text="rewards earn rates fees",
                collections=["card_facts", "card_milestones"],
            )
            
            if not retrieval_result.chunks:
                continue
            
            facts = self.extractor.extract(retrieval_result)
            
            recommendations = self.optimizer.optimize(
                transaction=transaction,
                user_profile=user_profile,
                candidate_cards=[facts],
            )
            
            if recommendations:
                candidate_recommendations.append(recommendations[0])
        
        # Sort by utility
        candidate_recommendations.sort(
            key=lambda x: x.utility_score.utility_inr,
            reverse=True
        )
        
        if not candidate_recommendations:
            return self._create_error_result(
                query_type=QueryType.ACQUISITION,
                error_message="Could not evaluate acquisition candidates",
                error_type="evaluation_failed",
            )
        
        top_rec = candidate_recommendations[0]
        
        return ReasoningResult(
            query_type=QueryType.ACQUISITION,
            success=True,
            top_card_id=top_rec.card_id,
            top_card_name=top_rec.card_name,
            top_card_utility_inr=top_rec.utility_score.utility_inr,
            alternative_cards=[
                {
                    "card_id": rec.card_id,
                    "card_name": rec.card_name,
                    "utility_inr": rec.utility_score.utility_inr,
                }
                for rec in candidate_recommendations[1:4]
            ],
            explanation=self._format_acquisition_explanation(
                top_rec, user_profile
            ),
            confidence_score=top_rec.confidence_score,
        )
    
    async def _handle_redemption(
        self,
        context: ReasoningContext,
    ) -> ReasoningResult:
        """
        Handle redemption query.
        
        User wants to know whether to redeem points now or hold.
        """
        intent = context.query_intent
        
        if not intent.redemption_card_id:
            return self._create_disambiguation_result(
                query_type=QueryType.REDEMPTION,
                message="Which card's points are you considering redeeming?",
                options=context.held_card_ids[:5] if context.held_card_ids else [
                    "Please specify a card"
                ],
            )
        
        # Retrieve redemption path information
        retrieval_result = self.retriever.retrieve(
            card_id=intent.redemption_card_id,
            query_text="redemption value transfer partners",
            collections=["redemption_paths", "card_facts"],
        )
        
        if not retrieval_result.chunks:
            return self._create_error_result(
                query_type=QueryType.REDEMPTION,
                error_message="No redemption information found",
                error_type="no_redemption_data",
            )
        
        facts = self.extractor.extract(retrieval_result)
        
        if not facts.redemption_paths:
            return ReasoningResult(
                query_type=QueryType.REDEMPTION,
                success=True,
                explanation=f"No redemption path information available for {facts.card_name}",
                confidence_score=0.5,
            )
        
        # Analyze redemption options
        redemption_analysis = {
            "card_name": facts.card_name,
            "redemption_paths": [
                {
                    "path": path.path_description,
                    "value_per_point_inr": path.value_per_point_inr,
                    "minimum_points": path.minimum_points,
                    "recommendation": "Best value" if path.value_per_point_inr == max(
                        p.value_per_point_inr for p in facts.redemption_paths
                    ) else "Alternative",
                }
                for path in facts.redemption_paths
            ],
        }
        
        return ReasoningResult(
            query_type=QueryType.REDEMPTION,
            success=True,
            redemption_analysis=redemption_analysis,
            explanation=self._format_redemption_explanation(redemption_analysis),
            source_citations=facts.source_chunk_ids,
            confidence_score=0.9,
        )
    
    async def _handle_devaluation_impact(
        self,
        context: ReasoningContext,
    ) -> ReasoningResult:
        """
        Handle devaluation impact query.
        
        User wants to know how a recent change affects their strategy.
        """
        intent = context.query_intent
        
        if not intent.devaluation_card_id:
            return self._create_disambiguation_result(
                query_type=QueryType.DEVALUATION_IMPACT,
                message="Which card's devaluation are you asking about?",
                options=["HDFC Millennia", "Axis Magnus", "Other card"],
            )
        
        # Retrieve update-specific chunks
        retrieval_result = self.retriever.retrieve(
            card_id=intent.devaluation_card_id,
            query_text="devaluation change update",
            collections=["card_updates", "card_facts"],
        )
        
        if not retrieval_result.chunks:
            return self._create_error_result(
                query_type=QueryType.DEVALUATION_IMPACT,
                error_message="No devaluation information found",
                error_type="no_update_data",
            )
        
        facts = self.extractor.extract(retrieval_result)
        
        # Simple impact analysis
        impact_analysis = {
            "card_name": facts.card_name,
            "has_recent_update": facts.has_recent_update,
            "data_freshness": facts.data_freshness_date,
            "impact": "Moderate" if facts.has_recent_update else "None detected",
        }
        
        return ReasoningResult(
            query_type=QueryType.DEVALUATION_IMPACT,
            success=True,
            devaluation_impact=impact_analysis,
            explanation=self._format_devaluation_explanation(impact_analysis),
            source_citations=facts.source_chunk_ids,
            has_recent_update=facts.has_recent_update,
            confidence_score=0.8,
        )
    
    async def _handle_general_strategy(
        self,
        context: ReasoningContext,
    ) -> ReasoningResult:
        """
        Handle general strategy query.
        
        User wants overall portfolio assessment.
        """
        if not context.held_card_ids:
            return ReasoningResult(
                query_type=QueryType.GENERAL_STRATEGY,
                success=True,
                explanation="Please tell me which cards you currently hold so I can assess your portfolio.",
                confidence_score=1.0,
            )
        
        # Analyze each held card
        portfolio_cards = []
        
        for card_id in context.held_card_ids[:5]:  # Limit to 5 cards
            retrieval_result = self.retriever.retrieve(
                card_id=card_id,
                query_text="rewards fees benefits",
                collections=["card_facts"],
            )
            
            if not retrieval_result.chunks:
                continue
            
            facts = self.extractor.extract(retrieval_result)
            
            portfolio_cards.append({
                "card_id": card_id,
                "card_name": facts.card_name,
                "annual_fee_inr": facts.annual_fee_inr,
                "earn_rate_count": len(facts.earn_rates),
                "milestone_count": len(facts.milestones),
            })
        
        portfolio_assessment = {
            "total_cards": len(context.held_card_ids),
            "analyzed_cards": portfolio_cards,
            "total_annual_fees": sum(c["annual_fee_inr"] for c in portfolio_cards),
        }
        
        return ReasoningResult(
            query_type=QueryType.GENERAL_STRATEGY,
            success=True,
            portfolio_assessment=portfolio_assessment,
            explanation=self._format_strategy_explanation(portfolio_assessment),
            confidence_score=0.8,
        )
    
    async def _handle_broad_recommendation(
        self,
        context: ReasoningContext,
    ) -> ReasoningResult:
        """
        Handle a broad/generic recommendation query.

        Per the tiering guidelines, generic requests ("best travel card?",
        "which card should I get?") must not jump straight to a specific card.
        We first check whether enough profile information exists; if not, we
        return clarifying questions. Once the profile is rich enough, we defer to
        the acquisition handler which recommends within the user's category and
        fee tier.
        """
        from ..conversation.clarifying_questions import (
            CLARIFYING_QUESTIONS,
            build_clarifying_message,
            has_sufficient_profile,
        )

        intent = context.query_intent

        primary_goal_known = bool(intent.category or intent.card_family_filter)
        annual_spend_known = bool(context.monthly_spend_by_category)
        signals_present = sum(
            [
                primary_goal_known,
                annual_spend_known,
                bool(context.held_card_ids),
            ]
        )

        if not has_sufficient_profile(
            primary_goal_known=primary_goal_known,
            annual_spend_known=annual_spend_known,
            signals_present=signals_present,
        ):
            return ReasoningResult(
                query_type=QueryType.BROAD_RECOMMENDATION,
                success=True,
                clarifying_questions_needed=True,
                clarifying_questions=list(CLARIFYING_QUESTIONS),
                explanation=build_clarifying_message(),
                confidence_score=1.0,
            )

        # Enough profile info: recommend via the acquisition path.
        result = await self._handle_acquisition(context)
        result.query_type = QueryType.BROAD_RECOMMENDATION
        return result

    # ========================================================================
    # HELPER METHODS
    # ========================================================================

    async def _resolve_candidate_cards(
        self,
        context: ReasoningContext,
    ) -> List[str]:
        """
        Resolve which cards to evaluate based on query intent.
        
        Priority order:
        1. Explicitly named cards
        2. Issuer filter
        3. Card family filter
        4. All held cards (if include_held_cards_only)
        5. All cards in registry (up to max_candidates)
        """
        intent = context.query_intent
        
        # Priority 1: Explicit cards
        if intent.specific_card_ids:
            return intent.specific_card_ids
        
        # Priority 2: Issuer filter
        if intent.issuer_filter:
            all_cards = self.registry.get_all_card_ids()
            return [
                card_id for card_id in all_cards
                if intent.issuer_filter.lower() in card_id.lower()
            ][:context.max_candidates]
        
        # Priority 3: Held cards only
        if intent.include_held_cards_only or context.held_card_ids:
            return context.held_card_ids[:context.max_candidates]
        
        # Priority 4: All cards
        all_cards = self.registry.get_all_card_ids()
        return all_cards[:context.max_candidates]
    
    def _build_user_profile(self, context: ReasoningContext) -> UserProfile:
        """Build UserProfile from ReasoningContext."""
        return UserProfile(
            user_id=context.user_id,
            persona=Persona.BALANCED,  # Default, should be inferred from conversation
            held_card_ids=context.held_card_ids,
            monthly_spend_by_category=context.monthly_spend_by_category,
        )
    
    def _compute_average_transaction(
        self,
        context: ReasoningContext,
    ) -> Dict[str, Any]:
        """Compute average transaction from user's spend pattern."""
        if not context.monthly_spend_by_category:
            return {"amount": 5000.0, "category": "general"}
        
        # Find most common category
        top_category = max(
            context.monthly_spend_by_category.items(),
            key=lambda x: x[1]
        )
        
        return {
            "amount": top_category[1] / 10,  # Assume 10 transactions per month
            "category": top_category[0],
        }
    
    def _estimate_milestone_value(self, milestone) -> float:
        """Estimate monetary value of a milestone benefit."""
        # Simplified valuation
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
    
    # ========================================================================
    # EXPLANATION FORMATTERS
    # ========================================================================
    
    def _format_transaction_explanation(
        self,
        top_rec: CardRecommendation,
        transaction: TransactionContext,
        alternatives: List[CardRecommendation],
    ) -> str:
        """Format explanation for transaction optimization."""
        lines = [
            f"For your ₹{transaction.amount_inr:,.0f} {transaction.category} transaction:",
            f"",
            f"**Best Card: {top_rec.card_name}**",
            f"- {top_rec.primary_reason}",
        ]
        
        for reason in top_rec.secondary_reasons:
            lines.append(f"- {reason}")
        
        if alternatives:
            lines.append(f"")
            lines.append(f"**Alternatives:**")
            for alt in alternatives:
                utility_diff = top_rec.utility_score.utility_inr - alt.utility_score.utility_inr
                lines.append(
                    f"- {alt.card_name}: ₹{utility_diff:.2f} less value"
                )
        
        return "\n".join(lines)
    
    def _format_comparison_explanation(
        self,
        comparison_data: Dict[str, Dict],
    ) -> str:
        """Format explanation for card comparison."""
        lines = ["**Card Comparison:**", ""]
        
        for card_id, data in comparison_data.items():
            lines.append(f"**{data['card_name']}**")
            lines.append(f"- Utility: ₹{data['utility_inr']:.2f}")
            lines.append(f"- Effective return: {data['effective_return_pct']:.2f}%")
            lines.append(f"- Annual fee: ₹{data['annual_fee_inr']:,.0f}")
            lines.append("")
        
        return "\n".join(lines)
    
    def _format_milestone_explanation(
        self,
        card_name: str,
        current_spend: float,
        milestones: List[Dict],
    ) -> str:
        """Format explanation for milestone advice."""
        lines = [
            f"**{card_name} Milestone Progress:**",
            f"Current spend: ₹{current_spend:,.0f}",
            "",
        ]
        
        for m in milestones:
            lines.append(f"**Milestone: ₹{m['threshold_inr']:,.0f}**")
            lines.append(f"- Benefit: {m['benefit']}")
            lines.append(f"- Remaining: ₹{m['remaining_inr']:,.0f}")
            lines.append(f"- {m['recommendation']}")
            lines.append("")
        
        return "\n".join(lines)
    
    def _format_acquisition_explanation(
        self,
        top_rec: CardRecommendation,
        user_profile: UserProfile,
    ) -> str:
        """Format explanation for acquisition recommendation."""
        return f"""**Recommended Card to Acquire: {top_rec.card_name}**

{top_rec.primary_reason}

Based on your spend pattern, this card would provide ₹{top_rec.utility_score.utility_inr:.2f} in value per typical transaction.

{chr(10).join('- ' + reason for reason in top_rec.secondary_reasons)}
"""
    
    def _format_redemption_explanation(
        self,
        analysis: Dict,
    ) -> str:
        """Format explanation for redemption advice."""
        lines = [
            f"**{analysis['card_name']} Redemption Options:**",
            "",
        ]
        
        for path in analysis["redemption_paths"]:
            lines.append(f"**{path['path']}** ({path['recommendation']})")
            lines.append(f"- Value: ₹{path['value_per_point_inr']:.2f} per point")
            lines.append(f"- Minimum: {path['minimum_points']:,} points")
            lines.append("")
        
        return "\n".join(lines)
    
    def _format_devaluation_explanation(
        self,
        analysis: Dict,
    ) -> str:
        """Format explanation for devaluation impact."""
        if analysis["has_recent_update"]:
            return f"""**{analysis['card_name']} Devaluation Impact:**

Recent changes detected (as of {analysis['data_freshness']}).
Impact level: {analysis['impact']}

Review the updated earn rates and benefits to assess how this affects your strategy.
"""
        else:
            return f"No recent devaluations detected for {analysis['card_name']}."
    
    def _format_strategy_explanation(
        self,
        assessment: Dict,
    ) -> str:
        """Format explanation for general strategy."""
        lines = [
            f"**Your Card Portfolio ({assessment['total_cards']} cards):**",
            f"Total annual fees: ₹{assessment['total_annual_fees']:,.0f}",
            "",
        ]
        
        for card in assessment["analyzed_cards"]:
            lines.append(f"**{card['card_name']}**")
            lines.append(f"- Annual fee: ₹{card['annual_fee_inr']:,.0f}")
            lines.append(f"- Earn rates: {card['earn_rate_count']} categories")
            lines.append(f"- Milestones: {card['milestone_count']}")
            lines.append("")
        
        return "\n".join(lines)
    
    # ========================================================================
    # RESULT BUILDERS
    # ========================================================================
    
    def _create_error_result(
        self,
        query_type: QueryType,
        error_message: str,
        error_type: str,
    ) -> ReasoningResult:
        """Create an error result."""
        return ReasoningResult(
            query_type=query_type,
            success=False,
            error_message=error_message,
            error_type=error_type,
            explanation=f"Error: {error_message}",
            confidence_score=0.0,
        )
    
    def _create_disambiguation_result(
        self,
        query_type: QueryType,
        message: str,
        options: List[str],
    ) -> ReasoningResult:
        """Create a disambiguation result."""
        return ReasoningResult(
            query_type=query_type,
            success=True,
            disambiguation_needed=True,
            disambiguation_options=options,
            explanation=message,
            confidence_score=0.5,
        )


# Made with Bob