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

import re
from dataclasses import dataclass
from ..conversation.session import ConversationSession
from ..conversation.intent_extractor import IntentExtractor
from ..conversation.profile_builder import ProfileBuilder
from ..retrieval.retriever import RetrievalEngine, _detect_query_type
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
from ..conversation.intent_extractor import ExtractedIntent
from ..resolution.card_resolver import CardAliasIndex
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


    async def _handle_eligibility_lookup(
        self,
        intent: ExtractedIntent,
        session: ConversationSession,
        is_eligibility: bool = False,
        alias_resolver: CardAliasIndex | None = None,
    ) -> ReasoningOutput | None:
        """
        Short-circuit for specific-card eligibility queries.

        When the user names a card and asks about eligibility, retrieve
        ONLY the eligibility criteria, extract the income threshold,
        compare against the user's stated income, and return a direct
        yes/no answer. No utility computation, no ranking, no comparison.

        is_eligibility: caller-resolved flag (LLM type OR keyword heuristic).
        Avoids re-deriving the type inside the handler and handles the case
        where the LLM misclassifies an eligibility question as "recommendation".
        """
        if not is_eligibility:
            return None

        # Priority 1: deterministic alias scan over the raw query text.
        # This catches cases where the LLM failed to extract the card name
        # (e.g. "I'm talking about HSBC Travel One") while session state
        # holds a stale card from the previous turn.
        card_id: str | None = None
        if alias_resolver is not None:
            detected = alias_resolver.extract_from_text(intent.raw_query)
            if detected:
                card_id = detected[0]

        # Priority 2: LLM-extracted card names (validated against the store)
        if card_id is None and intent.mentioned_card_ids:
            card_id = intent.mentioned_card_ids[0]

        # Priority 3: session fallback — ONLY for genuine card-free follow-ups
        # like "What if my salary is 7LPA?" where the user names no card at all.
        # Guard: if the raw query contains any recognisable card or issuer token
        # (even a short one like "amex"), the user is referring to a specific card
        # that the resolver couldn't pin down — ask a clarifying question instead
        # of silently re-using the previous turn's card.
        if card_id is None and session.last_recommendation_card_id:
            has_card_word = (
                alias_resolver is not None
                and alias_resolver.contains_card_reference(intent.raw_query)
            )
            if not has_card_word:
                card_id = session.last_recommendation_card_id

        if card_id is None:
            # The user asked an eligibility question but named no specific card
            # and there is no prior card in session. Falling through to the
            # generic recommendation flow would produce a confusing non-answer,
            # so ask a clarifying question instead.
            try:
                manifests = self._registry.get_all_cards(active_only=True)
                card_names = [m.card_name for m in manifests[:3]]
            except Exception:
                card_names = []

            if not card_names:
                # Registry empty (dev/test) — pretty-print raw slugs
                card_names = [
                    cid.replace("_", " ").title()
                    for cid in self._store.get_all_card_ids()[:3]
                ]

            if card_names:
                options = ", ".join(card_names)
                clarifier = (
                    f"I'd be happy to check eligibility for you. "
                    f"Which card are you asking about — {options}?"
                )
            else:
                clarifier = (
                    "I'd be happy to check eligibility for you. "
                    "Could you tell me which card you have in mind?"
                )

            session.add_turn(role="assistant", content=clarifier)
            return ReasoningOutput(
                recommendation_text=clarifier,
                top_card_id=None,
                top_card_name=None,
                utility_breakdown=None,
                source_citations=[],
                has_recent_update=False,
                confidence="high",
                updated_session=session,
            )

        # Build a targeted retrieval query scoped to this card's eligibility section
        elig_query = RetrievalQuery(
            query_text=f"{card_id} eligibility criteria income requirements",
            card_ids=[card_id],
            collections=[CollectionName.CARD_FACTS, CollectionName.CARD_UPDATES],
            include_expired=False,
            min_similarity=0.0,  # We want the eligibility chunk even if semantic score is low
        )

        result = self._retriever.retrieve(elig_query)

        if not result.primary_chunks:
            return ReasoningOutput(
                recommendation_text=(
                    f"I couldn't find eligibility criteria for {card_id.replace('_', ' ').title()}. "
                    "The information may not have been ingested yet."
                ),
                top_card_id=None,
                top_card_name=None,
                utility_breakdown=None,
                source_citations=[],
                has_recent_update=False,
                confidence="low",
                updated_session=session,
            )

        # income_threshold_inr is promoted into chunk metadata at ingestion time.
        # Read it directly from the first eligibility chunk — no LLM extraction needed.
        income_threshold: int | None = None
        for chunk in result.primary_chunks:
            val = chunk.metadata.get("income_threshold_inr")
            if val is not None:
                try:
                    income_threshold = int(val)
                except (TypeError, ValueError):
                    pass
                if income_threshold:
                    break

        # Fallback: regex over chunk text if the metadata field was not populated.
        # Multiple patterns handle the variety of formats seen across issuers:
        #   "minimum annual income of INR 6,00,000"   (HDFC / ICICI style)
        #   "Personal annual income must be INR6 lakhs or above"  (Amex style)
        #   "income of ₹6,00,000"
        #   "INR6 lakhs or above"  (bare currency prefix + lakh word)
        _INCOME_PATTERNS = [
            r"(?:minimum\s+)?annual\s+income.*?(?:INR|₹|Rs\.?)\s*([\d,]+)",
            r"income\s+(?:must\s+be|of)\s+(?:INR|₹|Rs\.?)\s*([\d,]+)",
            r"(?:INR|₹|Rs\.?)\s*([\d,]+)\s*(?:lakhs?|lacs?|lpa)",
        ]
        if not income_threshold:
            for chunk in result.primary_chunks:
                if chunk.section_type == "eligibility" or "eligibility" in chunk.content.lower():
                    content_lower = chunk.content.lower()
                    for pattern in _INCOME_PATTERNS:
                        match = re.search(pattern, chunk.content, re.IGNORECASE)
                        if match:
                            raw = match.group(1).replace(",", "")
                            if "lakh" in content_lower or "lac" in content_lower or "lpa" in content_lower:
                                income_threshold = int(float(raw) * 100_000)
                            else:
                                income_threshold = int(raw)
                            break
                if income_threshold:
                    break

        # Get user's stated annual income.
        # Priority order:
        #   1. annual_income_inr from profile (LLM-extracted, format-agnostic)
        #   2. monthly_income_inr × 12 from profile (LLM-extracted monthly figure)
        #   3. Deterministic regex over the raw query — catches formats the LLM
        #      misses on any given run ("5LPA", "5 LPA", "₹6,00,000", etc.)
        #   4. Walk history for the most recent income-bearing user turn
        if session.profile.annual_income_inr:
            user_income = int(session.profile.annual_income_inr)
        elif session.profile.monthly_income_inr:
            user_income = int(session.profile.monthly_income_inr * 12)
        else:
            from ..retrieval.retriever import RetrievalEngine
            parsed = RetrievalEngine._extract_income_inr(intent.raw_query)
            if parsed is None:
                # Check history for a salary figure from prior turns
                from ..retrieval.retriever import _INCOME_EXTRACT as _RE
                for turn in reversed(session.history):
                    if turn.role == "user":
                        m = _RE.search(turn.content)
                        if m:
                            parsed = RetrievalEngine._extract_income_inr(turn.content)
                            break
            user_income = parsed

        # Derive display name from chunk metadata (card_name field set at ingestion)
        card_display_name = (
            result.primary_chunks[0].card_name
            if result.primary_chunks
            else card_id.replace("_", " ").title()
        )

        if income_threshold and user_income:
            if user_income >= income_threshold:
                answer = (
                    f"Yes, you are eligible for the {card_display_name}. "
                    f"The card requires a minimum annual income of ₹{income_threshold:,}, "
                    f"and your income of ₹{user_income:,} meets this requirement."
                )
            else:
                shortfall = income_threshold - user_income
                answer = (
                    f"No, you are not eligible for the {card_display_name} based on income. "
                    f"The card requires a minimum annual income of ₹{income_threshold:,} for salaried applicants. "
                    f"Your ₹{user_income:,} salary falls short by ₹{shortfall:,}."
                )
        elif income_threshold:
            # User income unknown — just state the criteria
            answer = (
                f"The {card_display_name} requires a minimum annual income of ₹{income_threshold:,} "
                f"for salaried applicants. I don't have your income on file to confirm eligibility."
            )
        else:
            # Couldn't extract threshold — fall back to generic explanation
            answer = (
                f"I found the eligibility criteria for {card_display_name} but couldn't extract "
                f"a specific income threshold. Here are the requirements:\n\n"
                f"{result.primary_chunks[0].content[:800]}"
            )

        session.add_turn(role="assistant", content=answer)
        # Persist the card so follow-up turns ("What if my salary is 7LPA?") can
        # re-use it without the user repeating the card name.
        session.last_recommendation_card_id = card_id

        return ReasoningOutput(
            recommendation_text=answer,
            top_card_id=card_id,
            top_card_name=card_display_name,
            utility_breakdown=None,
            source_citations=[c.chunk_id for c in result.primary_chunks],
            has_recent_update=any(c.content_layer == "card_update" for c in result.primary_chunks),
            confidence="high" if income_threshold else "medium",
            updated_session=session,
        )

    async def process(
        self,
        user_prompt: str,
        session: ConversationSession,
    ) -> ReasoningOutput:

        log.info("reasoning_start", prompt_preview=user_prompt[:80])

        # 1. Extract intent + update user profile.
        # Pass known card IDs so the extractor can validate/resolve LLM-returned
        # names (including partial names like "Travel One") against the live index.
        known_card_ids = self._store.get_all_card_ids()
        log.debug("engine_known_cards", count=len(known_card_ids), cards=known_card_ids)
        intent = await self._intent_extractor.extract(
            user_prompt, session.history, known_card_ids=known_card_ids
        )
        session.profile = await self._profile_builder.extract_from_prompt(
            user_prompt, session.profile
        )
        session.add_turn(role="user", content=user_prompt)

        # Short-circuit for eligibility queries.  Use both the LLM's intent_type
        # and the retriever's deterministic heuristic as a safety net — the LLM
        # may misclassify but the keyword regex rarely does.  Pass the live alias
        # resolver so "Travel One" is counted as a card hit for type detection.
        alias_resolver = CardAliasIndex.from_card_ids(known_card_ids)
        is_eligibility = (
            intent.intent_type == "eligibility"
            or _detect_query_type(intent.raw_query, alias_resolver) == "eligibility"
        )
        if is_eligibility:
            eligibility_result = await self._handle_eligibility_lookup(
                intent, session, is_eligibility=True, alias_resolver=alias_resolver
            )
            if eligibility_result:
                return eligibility_result

        # 2a. Broad-recommendation short-circuit.
        # "Best card", "which card should I get?" — is_broad_recommendation=True.
        # These are legitimate all-card searches BUT only once the profile is rich
        # enough to rank meaningfully.  Until then, return clarifying questions so
        # the engine doesn't waste 3 LLM calls producing a generic non-answer.
        if intent.is_broad_recommendation:
            from ..conversation.clarifying_questions import (
                CLARIFYING_QUESTIONS,
                build_clarifying_message,
                has_sufficient_profile,
            )
            primary_goal_known = bool(session.profile.persona_hint)
            annual_spend_known = bool(session.profile.spend_patterns or session.profile.monthly_spend_inr)
            signals_present = sum([
                primary_goal_known,
                annual_spend_known,
                bool(session.profile.held_card_ids),
                bool(session.profile.annual_income_inr or session.profile.monthly_income_inr),
                bool(session.profile.travels_internationally),
            ])
            if not has_sufficient_profile(
                primary_goal_known=primary_goal_known,
                annual_spend_known=annual_spend_known,
                signals_present=signals_present,
            ):
                clarifier = build_clarifying_message()
                log.info("broad_query_clarifying", signals_present=signals_present,
                         prompt_preview=user_prompt[:60])
                session.add_turn(role="assistant", content=clarifier)
                return ReasoningOutput(
                    recommendation_text=clarifier,
                    top_card_id=None,
                    top_card_name=None,
                    utility_breakdown=None,
                    source_citations=[],
                    has_recent_update=False,
                    confidence="high",
                    updated_session=session,
                )
            # Profile is rich enough — fall through to full ranking pipeline.

        # 2b. Determine candidate cards.
        # Guard: if the resolver found no card signal at all AND this is not a
        # broad "help me choose" query, the user named a specific card the system
        # couldn't identify.  Returning all cards produces a confusing dense
        # search result — ask a clarifying question instead.
        no_card_resolved = (
            not alias_resolver.contains_card_reference(intent.raw_query)
            and not intent.mentioned_card_ids
            and not session.profile.held_card_ids
            and not intent.is_broad_recommendation
        )
        if no_card_resolved:
            try:
                manifests = self._registry.get_all_cards(active_only=True)
                card_names = [m.card_name for m in manifests[:3]]
            except Exception:
                card_names = []
            if not card_names:
                card_names = [
                    cid.replace("_", " ").title()
                    for cid in known_card_ids[:3]
                ]
            if card_names:
                options = ", ".join(card_names)
                clarifier = (
                    f"Could you clarify which card you're asking about? "
                    f"For example: {options}."
                )
            else:
                clarifier = "Could you clarify which card you're asking about?"
            log.info("clarifying_question_sent", reason="no_card_resolved",
                     prompt_preview=user_prompt[:60])
            session.add_turn(role="assistant", content=clarifier)
            return ReasoningOutput(
                recommendation_text=clarifier,
                top_card_id=None,
                top_card_name=None,
                utility_breakdown=None,
                source_citations=[],
                has_recent_update=False,
                confidence="high",
                updated_session=session,
            )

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
        all_card_ids = self._store.get_all_card_ids()
        resolver = CardAliasIndex.from_card_ids(all_card_ids)

        # Priority 1: deterministic alias scan — more reliable than LLM extraction.
        # Catches card names the LLM failed to lift out of the raw query text.
        detected = resolver.extract_from_text(intent.raw_query)
        if detected:
            return [c for c in detected if c in all_card_ids]

        # Priority 2: LLM-extracted card IDs (already validated by the extractor)
        if intent.mentioned_card_ids:
            valid = [cid for cid in intent.mentioned_card_ids if cid in all_card_ids]
            if valid:
                return valid

        # Priority 3: cards the user already holds (scoped comparison)
        if session.profile.held_card_ids:
            valid = [cid for cid in session.profile.held_card_ids if cid in all_card_ids]
            if valid:
                return valid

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
