"""
Reasoning Engine.

The complete pipeline:
  User prompt
    → profile update
    → RAG retrieval
    → fact extraction
    → utility computation
    → constraint check
    → ranking
    → grounded explanation

This engine is stateless per call — all state comes in via session.
"""

from dataclasses import dataclass
from ..conversation.session import ConversationSession
from ..conversation.intent_extractor import IntentExtractor
from ..conversation.profile_builder import ProfileBuilder
from ..retrieval.retriever import RetrievalEngine
from ..retrieval.models import RetrievalQuery
from ..extraction.fact_extractor import FactExtractor
from ..extraction.fact_schema import ExtractedCardFacts
from ..optimization.utility import RetrievalBasedUtilityCalculator
from ..optimization.weights import get_weights, UserPersona, RiskTolerance
from ..optimization.constraints import RetrievalBasedConstraintChecker
from ..ranking.ranker import RecommendationRanker
from ..explanation.generator import GroundedExplanationGenerator
from ..vector_store import VectorStore, CollectionName
from ..registry.store import RegistryStore
from ..llm import get_llm
from ..config import settings
import structlog

log = structlog.get_logger()


@dataclass
class ReasoningOutput:
    recommendation_text: str         # Full grounded explanation
    top_card_id: str | None
    top_card_name: str | None
    utility_breakdown: dict | None
    source_citations: list[str]       # Chunk IDs used in reasoning
    has_recent_update: bool           # Flags if a devaluation affected this recommendation
    confidence: str                   # "high", "medium", "low"
    updated_session: ConversationSession


class ReasoningEngine:

    def __init__(self):
        self._intent_extractor = IntentExtractor()
        self._profile_builder = ProfileBuilder()
        
        # Initialize dependencies
        self._store = VectorStore()
        self._registry = RegistryStore()
        self._llm = get_llm(settings.llm_provider)
        
        # Initialize components with dependencies
        self._retriever = RetrievalEngine(
            vector_store=self._store,
            registry_store=self._registry
        )
        self._fact_extractor = FactExtractor()
        self._utility_calc = RetrievalBasedUtilityCalculator()
        self._constraint_checker = RetrievalBasedConstraintChecker()
        self._ranker = RecommendationRanker()
        self._explainer = GroundedExplanationGenerator()

    async def process(
        self,
        user_prompt: str,
        session: ConversationSession,
    ) -> ReasoningOutput:

        log.info("reasoning_start", prompt_preview=user_prompt[:80])

        # 1. Extract intent + update user profile
        # Pass known card IDs so the extractor can validate LLM-returned names
        # against the live index rather than relying on a hardcoded mapping stub.
        known_card_ids = self._store.get_all_card_ids()
        intent = await self._intent_extractor.extract(
            user_prompt, session.history, known_card_ids=known_card_ids
        )
        session.profile = await self._profile_builder.extract_from_prompt(
            user_prompt, session.profile
        )
        session.add_turn(role="user", content=user_prompt)

        # 2. Determine candidate cards
        candidate_cards = self._resolve_candidate_cards(intent, session)
        log.info("candidates_resolved", cards=candidate_cards)

        # 3. Retrieve relevant chunks for each candidate
        # Build a targeted query from intent + user spend pattern
        retrieval_query = self._build_retrieval_query(intent, session)

        all_facts: dict[str, ExtractedCardFacts] = {}
        all_citations: list[str] = []

        for card_id in candidate_cards:
            query_obj = RetrievalQuery(
                query_text=retrieval_query,
                card_ids=[card_id],
                # CollectionName enums are required — plain strings fail Pydantic validation.
                collections=[
                    CollectionName.CARD_FACTS,
                    CollectionName.CARD_UPDATES,
                    CollectionName.CARD_MILESTONES,
                    CollectionName.MERCHANT_OFFERS,
                ],
                include_expired=True,
                min_similarity=settings.retrieval_min_relevance,
            )
            result = self._retriever.retrieve(query_obj)
            if not result.primary_chunks:
                log.warning("no_chunks_for_card", card_id=card_id)
                continue

            facts = await self._fact_extractor.extract(card_id, result)
            all_facts[card_id] = facts
            all_citations.extend(facts.source_chunk_ids)

        if not all_facts:
            return ReasoningOutput(
                recommendation_text="I couldn't find sufficient information about the requested cards. "
                                     "Please ensure card documents have been ingested.",
                top_card_id=None, top_card_name=None,
                utility_breakdown=None, source_citations=[],
                has_recent_update=False, confidence="low",
                updated_session=session,
            )

        # 4. Compute utility for each card using extracted facts
        weights = get_weights(
            persona=self._map_persona(session.profile.persona_hint),
            risk_tolerance=self._map_risk(session.profile),
            liquidity_stress_score=self._compute_stress(session.profile),
        )

        utilities = {}
        for card_id, facts in all_facts.items():
            util = self._utility_calc.compute(
                facts=facts,
                intent=intent,
                profile=session.profile,
                weights=weights,
            )
            utilities[card_id] = util

        # 5. Constraint check
        constraints = {}
        for card_id, facts in all_facts.items():
            constraint = self._constraint_checker.check(facts, intent, session.profile)
            constraints[card_id] = constraint

        # 6. Rank
        ranking = self._ranker.rank_from_utilities(utilities, constraints, all_facts)

        # 7. Generate grounded explanation
        top = ranking.top_recommendation
        has_update = any(f.has_recent_update for f in all_facts.values())

        explanation = await self._explainer.generate(
            user_prompt=user_prompt,
            intent=intent,
            ranking=ranking,
            all_facts=all_facts,
            has_recent_update=has_update,
        )

        session.add_turn(role="assistant", content=explanation)
        session.last_recommendation_card_id = top.card_id if top else None

        confidence = "high" if len(all_citations) > 4 else "medium" if all_citations else "low"

        return ReasoningOutput(
            recommendation_text=explanation,
            top_card_id=top.card_id if top else None,
            top_card_name=top.card_name if top else None,
            utility_breakdown=top.utility_breakdown.to_explanation_dict() if top else None,
            source_citations=list(set(all_citations))[:10],
            has_recent_update=has_update,
            confidence=confidence,
            updated_session=session,
        )

    def _resolve_candidate_cards(self, intent, session) -> list[str]:
        """Determine which cards to evaluate."""
        # Get all available cards
        all_card_ids = self._store.get_all_card_ids()
        
        # If user mentioned specific cards, validate they exist
        if intent.mentioned_card_ids:
            valid_mentioned = [cid for cid in intent.mentioned_card_ids if cid in all_card_ids]
            if valid_mentioned:
                return valid_mentioned
        
        # If user has held cards in profile, validate they exist
        if session.profile.held_card_ids:
            valid_held = [cid for cid in session.profile.held_card_ids if cid in all_card_ids]
            if valid_held:
                return valid_held
        
        # Default: all ingested cards
        return all_card_ids

    def _build_retrieval_query(self, intent, session) -> str:
        """Build a targeted retrieval query from intent + spend pattern."""
        query_parts = [intent.raw_query]
        # Always include core fact terms so fees/earn-rates/redemption chunks are retrieved
        query_parts.append("earn rates annual fee redemption reward points")
        if session.profile.spend_patterns:
            top_cats = sorted(session.profile.spend_patterns, key=lambda p: p.monthly_amount_inr, reverse=True)[:3]
            query_parts.append(f"reward rates for {', '.join(p.category for p in top_cats)}")
        if intent.is_about_devaluation:
            query_parts.append("policy update devaluation change effective date")
        if intent.is_about_milestone:
            query_parts.append("milestone spend threshold bonus points")
        return " ".join(query_parts)

    def _map_persona(self, hint):
        mapping = {
            "traveler": UserPersona.TRAVELER,
            "cashback_optimizer": UserPersona.CASHBACK_OPTIMIZER,
            "debt_stressed": UserPersona.DEBT_STRESSED,
            "milestone_hunter": UserPersona.MILESTONE_HUNTER,
        }
        return mapping.get(hint or "", UserPersona.BALANCED)

    def _map_risk(self, profile):
        if profile.has_outstanding:
            return RiskTolerance.CONSERVATIVE
        return RiskTolerance.MODERATE

    def _compute_stress(self, profile) -> float:
        if profile.has_outstanding and profile.outstanding_amount_inr and profile.monthly_income_inr:
            ratio = profile.outstanding_amount_inr / profile.monthly_income_inr
            return min(ratio / 3.0, 1.0)
        return 0.0 if not profile.has_outstanding else 0.3

# Made with Bob
