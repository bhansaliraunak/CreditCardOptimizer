"""
Retrieval Engine

Authority-aware, conflict-detecting retrieval from the knowledge store.

Redesign changes (from RAG Pipeline Redesign spec):
- Fix 8: Conflict detection replaced with date-based update-supersedes-fact
  resolution. A card_update chunk always takes precedence over a card_fact
  chunk for the same (card_id, section_type) if its effective_date is newer,
  regardless of authority tier. The old logic was inverting this, demoting
  fresh devaluation notices in favour of stale base facts.
- Fix 9: Query-type-aware routing using lightweight deterministic heuristics
  (comparison / eligibility / feature-specific / general recommendation).
- Fix 10: Comparison queries are decomposed into independent per-card
  sub-queries, each retrieved with a card_id filter, then merged into a
  tagged context before the LLM sees it.
"""

import re
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
import structlog
from ..resolution.card_resolver import CardAliasIndex

# Regex to extract a numeric INR figure from eligibility queries.
# Matches patterns like: "₹6 LPA", "6 lpa", "₹6,00,000", "Rs. 6L", "6 lakhs per annum"
_INCOME_EXTRACT = re.compile(
    r"""
    (?:₹|rs\.?\s*)?                     # optional ₹ / Rs
    (\d[\d,]*(?:\.\d+)?)                 # the numeric part (may have commas or decimal)
    \s*
    (?:
        lpa |                            # 6 LPA
        lakhs?\s+per\s+annum |          # 6 lakhs per annum
        l\.?p\.?a\.? |                  # 6 l.p.a
        lakhs? |                        # 6 lakh (treat as annual)
        cr\.? |                         # crore
        crore |
        k\b                             # 6k / 60k (treat as monthly → annualise)
    )
    |
    (?:₹|rs\.?\s*)(\d[\d,]{4,})         # bare large rupee amount: ₹6,00,000 / ₹600000
    """,
    re.IGNORECASE | re.VERBOSE,
)

from ..vector_store import VectorStore, CollectionName
from ..registry.store import RegistryStore
from .models import (
    RetrievalQuery,
    RetrievalResult,
    RetrievedChunk,
    ConflictInfo,
)

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Query-type detection  (Fix 9)
# ---------------------------------------------------------------------------

_COMPARISON_KEYWORDS = re.compile(
    r"\b(vs\.?|versus|compare|comparison|or|between)\b", re.IGNORECASE
)
_ELIGIBILITY_KEYWORDS = re.compile(
    r"\b(eligible|eligib|salary|income|lpa|lakhs? per annum|per month|age|self.employed)\b",
    re.IGNORECASE,
)
_FEATURE_KEYWORDS = re.compile(
    r"\b(lounge|reward rate|forex|movie|cashback|earn rate|milestone|annual fee|which card)\b"
    r"|\b(best|highest|most)\b.{0,30}\b(lounge|reward|forex|cashback|earn|movie|fuel|travel benefit)\b",
    re.IGNORECASE,
)

def _extract_card_names(
    query_text: str,
    resolver: Optional["CardAliasIndex"] = None,
) -> list[str]:
    """
    Return canonical card_id slugs mentioned in the query.

    Delegates entirely to CardAliasIndex, which is built at runtime from the
    live vector store card IDs.  Returns an empty list when no resolver is
    available (safe default — callers treat zero card hits as 'general' query).
    """
    if resolver is not None:
        return resolver.extract_from_text(query_text)
    return []


def _detect_query_type(
    query_text: str,
    resolver: Optional["CardAliasIndex"] = None,
) -> str:
    """
    Classify query into one of four types using deterministic heuristics.

    Returns: "comparison" | "eligibility" | "feature" | "general"
    """
    card_hits = len(_extract_card_names(query_text, resolver))

    if card_hits >= 2 and _COMPARISON_KEYWORDS.search(query_text):
        return "comparison"
    if _ELIGIBILITY_KEYWORDS.search(query_text):
        return "eligibility"
    if _FEATURE_KEYWORDS.search(query_text) and card_hits == 0:
        return "feature"
    return "general"


# ---------------------------------------------------------------------------
# Conflict resolution  (Fix 8)
# ---------------------------------------------------------------------------

def resolve_conflicts(
    chunks: List[RetrievedChunk],
) -> Tuple[List[RetrievedChunk], List[RetrievedChunk], List[ConflictInfo]]:
    """
    Fix 8: Update-supersedes-fact conflict resolution.

    Groups chunks by (card_id, section_type). When a group contains both
    card_update and card_fact content layers, the newest card_update always
    wins regardless of authority tier. This is a domain rule — devaluation
    notices exist specifically to override stale base facts.

    The old authority-tier-based logic was demoting fresh updates because
    card_update documents tend to have higher tier numbers (lower authority)
    than official card_profile documents.

    Returns:
        (primary_chunks, context_chunks, conflict_list)
        Superseded card_fact chunks are moved to context with is_superseded=True
        so the LLM still has access to them but knows they are stale.
    """
    # Group by (card_id, section_type); fall back to topic_primary for chunks
    # that predate the section_type field.
    groups: Dict[Tuple[str, str], List[RetrievedChunk]] = defaultdict(list)
    for chunk in chunks:
        section_key = chunk.section_type or chunk.topic_primary or "unknown"
        key = (chunk.card_id, section_key)
        groups[key].append(chunk)

    primary_chunks: List[RetrievedChunk] = []
    context_chunks: List[RetrievedChunk] = []
    conflicts: List[ConflictInfo] = []

    for (card_id, section), group in groups.items():
        if len(group) == 1:
            primary_chunks.append(group[0])
            continue

        updates = [c for c in group if c.content_layer == "card_update"]
        facts = [c for c in group if c.content_layer != "card_update"]

        if updates:
            # Newest update wins
            newest_update = max(
                updates,
                key=lambda c: c.effective_date or "1970-01-01",
            )
            primary_chunks.append(newest_update)

            # All other updates and all facts are context-only and superseded
            for chunk in group:
                if chunk.chunk_id == newest_update.chunk_id:
                    continue
                chunk.is_superseded = True
                context_chunks.append(chunk)
                conflicts.append(ConflictInfo(
                    card_id=card_id,
                    topic=section,
                    primary_chunk_id=newest_update.chunk_id,
                    primary_authority=newest_update.authority_tier,
                    conflicting_chunk_id=chunk.chunk_id,
                    conflicting_authority=chunk.authority_tier,
                    description=(
                        f"Update supersedes fact on {card_id}/{section}: "
                        f"update effective {newest_update.effective_date} "
                        f"overrides chunk from {chunk.effective_date}"
                    ),
                ))
        else:
            # No updates — keep the highest-authority chunk as primary
            group_sorted = sorted(group, key=lambda c: c.authority_tier)
            primary_chunks.append(group_sorted[0])
            for chunk in group_sorted[1:]:
                primary_chunks.append(chunk)  # Complementary facts, not conflicts

    return primary_chunks, context_chunks, conflicts


# ---------------------------------------------------------------------------
# Retrieval Engine
# ---------------------------------------------------------------------------

class RetrievalEngine:
    """
    Authority-aware retrieval engine.

    Implements multi-collection search with composite ranking,
    update-supersedes-fact conflict resolution, query-type routing,
    and comparison query decomposition.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        registry_store: RegistryStore,
    ):
        self.vector_store = vector_store
        self.registry_store = registry_store
        # Build the live alias index.  Try the registry first; if it has no cards
        # (common when the SQLite DB hasn't been populated yet) seed from the
        # vector store's card IDs instead so partial-name matching still works.
        alias_index = CardAliasIndex.from_registry(registry_store)
        if not alias_index._alias_map:
            vs_card_ids = self.vector_store.get_all_card_ids()
            if vs_card_ids:
                alias_index = CardAliasIndex.from_card_ids(vs_card_ids)
                logger.debug("alias_index_seeded_from_vector_store", card_count=len(vs_card_ids))
        self._alias_resolver: CardAliasIndex = alias_index
        self._known_card_slugs: list[str] = self._load_card_slugs()
        logger.info(
            "retrieval_engine_initialized",
            known_cards=len(self._known_card_slugs),
        )

    def _load_card_slugs(self) -> list[str]:
        """Return all card slugs from the vector store (used for logging/stats only)."""
        try:
            slugs = self.vector_store.get_all_card_ids()
            if slugs:
                logger.debug("card_slugs_loaded_from_vector_store", count=len(slugs))
                return slugs
        except Exception as exc:
            logger.debug("card_slug_load_failed", error=str(exc))
        return []

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        """
        Execute complete retrieval pipeline.

        Fix 9: Routes query through type-aware dispatch before retrieval.
        Fix 10: Comparison queries are decomposed into per-card sub-queries.

        Steps:
        1. Detect query type (comparison / eligibility / feature / general)
        2. Multi-collection retrieval (with comparison decomposition if needed)
        3. Relevance filtering
        4. Composite ranking
        5. Deduplication
        6. Update-supersedes-fact conflict resolution  (Fix 8)
        7. Completeness scoring
        8. Final top-k selection
        """
        logger.info(
            "retrieval_started",
            query_text=query.query_text,
            collections=query.collections,
            top_k=query.top_k,
        )

        # Fix 9: detect query type — pass live resolver for partial-name matching
        query_type = _detect_query_type(query.query_text, self._alias_resolver)
        logger.debug("query_type_detected", query_type=query_type)

        # Fix 10: comparison decomposition
        if query_type == "comparison":
            return self._retrieve_comparison(query)

        # Phase 3: structured-filter eligibility path
        if query_type == "eligibility":
            return self._retrieve_eligibility(query)

        # Standard single-path retrieval
        raw_chunks = self._multi_collection_retrieval(query)
        total_retrieved = len(raw_chunks)

        filtered_chunks = self._relevance_filtering(
            raw_chunks, query.min_similarity, query.include_expired
        )
        total_filtered = total_retrieved - len(filtered_chunks)

        ranked_chunks = self._authority_aware_ranking(
            filtered_chunks,
            query.semantic_weight,
            query.authority_weight,
            query.recency_weight,
        )

        deduplicated_chunks, total_deduplicated = self._deduplication(ranked_chunks)

        # Fix 8: date-based conflict resolution
        primary_chunks, context_chunks, conflicts = resolve_conflicts(deduplicated_chunks)

        completeness_score, missing_dimensions = self._completeness_scoring(
            primary_chunks, query.card_ids
        )

        final_primary = primary_chunks[:query.top_k]
        oldest_verification, freshness_days = self._calculate_freshness(final_primary)

        result = RetrievalResult(
            query=query,
            retrieved_at=datetime.utcnow(),
            primary_chunks=final_primary,
            context_chunks=context_chunks,
            conflicts=conflicts,
            has_conflicts=len(conflicts) > 0,
            completeness_score=completeness_score,
            missing_dimensions=missing_dimensions,
            has_knowledge_gaps=completeness_score < 70,
            oldest_verification=oldest_verification,
            data_freshness_days=freshness_days,
            total_retrieved=total_retrieved,
            total_filtered=total_filtered,
            total_deduplicated=total_deduplicated,
        )

        logger.info(
            "retrieval_complete",
            query_type=query_type,
            primary_chunks=len(final_primary),
            context_chunks=len(context_chunks),
            conflicts=len(conflicts),
            completeness=completeness_score,
        )

        return result

    # ------------------------------------------------------------------
    # Fix 10: Comparison query decomposition
    # ------------------------------------------------------------------

    def _retrieve_comparison(self, query: RetrievalQuery) -> RetrievalResult:
        """
        Fix 10: Decompose a comparison query into independent per-card
        sub-queries, retrieve each in parallel with a card_id filter,
        then merge into a tagged context.

        This prevents one card's data from dominating or cross-card
        attribution errors when both cards compete in a blended query.
        """
        card_names = _extract_card_names(query.query_text, self._alias_resolver)

        # If we can't identify two distinct cards, fall back to standard retrieval
        if len(card_names) < 2:
            logger.debug(
                "comparison_fallback",
                reason="fewer than 2 card names detected",
                query=query.query_text,
            )
            raw_chunks = self._multi_collection_retrieval(query)
        else:
            # Retrieve each card independently with a card_id filter
            per_card_chunks: dict[str, list] = {}
            for card_name in card_names[:2]:  # Limit to 2 cards for now
                card_query = query.model_copy(
                    update={"card_ids": [card_name.replace(" ", "-")]}
                )
                card_raw = self._multi_collection_retrieval(card_query)
                per_card_chunks[card_name] = card_raw

            # Merge — tag each raw dict with which card it came from so the
            # tag survives into the RetrievedChunk.metadata dict after ranking.
            # (chunk is a plain dict here; setdefault is valid.)
            raw_chunks = []
            for card_name, card_chunks in per_card_chunks.items():
                for chunk in card_chunks:
                    if "metadata" not in chunk:
                        chunk["metadata"] = {}
                    chunk["metadata"]["_comparison_card"] = card_name
                    raw_chunks.append(chunk)

        total_retrieved = len(raw_chunks)

        filtered_chunks = self._relevance_filtering(
            raw_chunks, query.min_similarity, query.include_expired
        )
        total_filtered = total_retrieved - len(filtered_chunks)

        ranked_chunks = self._authority_aware_ranking(
            filtered_chunks,
            query.semantic_weight,
            query.authority_weight,
            query.recency_weight,
        )

        deduplicated_chunks, total_deduplicated = self._deduplication(ranked_chunks)
        primary_chunks, context_chunks, conflicts = resolve_conflicts(deduplicated_chunks)
        completeness_score, missing_dimensions = self._completeness_scoring(
            primary_chunks, query.card_ids
        )

        final_primary = primary_chunks[:query.top_k]
        oldest_verification, freshness_days = self._calculate_freshness(final_primary)

        return RetrievalResult(
            query=query,
            retrieved_at=datetime.utcnow(),
            primary_chunks=final_primary,
            context_chunks=context_chunks,
            conflicts=conflicts,
            has_conflicts=len(conflicts) > 0,
            completeness_score=completeness_score,
            missing_dimensions=missing_dimensions,
            has_knowledge_gaps=completeness_score < 70,
            oldest_verification=oldest_verification,
            data_freshness_days=freshness_days,
            total_retrieved=total_retrieved,
            total_filtered=total_filtered,
            total_deduplicated=total_deduplicated,
        )

    # ------------------------------------------------------------------
    # Phase 3: Eligibility structured-filter path
    # ------------------------------------------------------------------

    def _retrieve_eligibility(self, query: RetrievalQuery) -> RetrievalResult:
        """
        Phase 3: Structured-filter-first path for eligibility queries.

        Algorithm (per spec section 2.7):
        1. Extract an income figure from the query text (regex, not LLM).
        2. Build a ChromaDB where-clause: income_threshold_inr <= stated_income
           (cards whose threshold is at or below the user's salary qualify).
        3. Filter by section_type=eligibility so we only pull eligibility chunks.
        4. Fall back to standard dense retrieval if no income figure is found,
           but still pin section_type=eligibility so the answer is grounded in
           the right content.

        This ensures eligibility answers are deterministic where the underlying
        fact is structured, rather than relying on embedding similarity.
        """
        income_inr = self._extract_income_inr(query.query_text)

        logger.debug(
            "eligibility_query",
            income_extracted=income_inr,
            query=query.query_text,
        )

        # Build a modified query that narrows to eligibility section_type chunks
        # and (if we got an income figure) filters on the promoted numeric field.
        extra_conditions: list[Dict[str, Any]] = [{"section_type": "eligibility"}]

        if income_inr is not None:
            # income_threshold_inr stored as int; include cards whose threshold
            # is at or below what the user earns — i.e. the user qualifies.
            extra_conditions.append({"income_threshold_inr": {"$lte": income_inr}})

        # Auto-detect card names mentioned in the query and inject a card_id
        # filter so the eligibility path doesn't bleed into unrelated cards.
        # Only applies when the caller hasn't already pinned card_ids.
        effective_card_ids = list(query.card_ids or [])
        if not effective_card_ids:
            detected_slugs = _extract_card_names(query.query_text, self._alias_resolver)
            if detected_slugs:
                effective_card_ids = detected_slugs
                logger.debug(
                    "eligibility_card_ids_auto_detected",
                    detected=detected_slugs,
                )

        # Build caller filter — use effective_card_ids (may include auto-detected ones)
        if effective_card_ids != list(query.card_ids or []):
            # Temporarily augment the query so _build_metadata_filter picks up slugs
            augmented_query = query.model_copy(update={"card_ids": effective_card_ids})
            caller_filter = self._build_metadata_filter(augmented_query)
        else:
            caller_filter = self._build_metadata_filter(query)

        if caller_filter:
            all_conditions = [caller_filter] + extra_conditions
        else:
            all_conditions = extra_conditions

        if len(all_conditions) == 1:
            elig_filter: Dict[str, Any] = all_conditions[0]
        else:
            elig_filter = {"$and": all_conditions}

        collections = query.collections or list(CollectionName)
        collection_names = [c.value if hasattr(c, "value") else str(c) for c in collections]

        results_by_collection = self.vector_store.query_text(
            query_text=query.query_text,
            collection_names=collection_names,
            n_results=query.top_k,
            where=elig_filter,
        )

        raw_chunks: List[Dict[str, Any]] = []
        for collection_name, chunks in results_by_collection.items():
            collection_enum = next(
                (c for c in collections if (c.value if hasattr(c, "value") else str(c)) == collection_name),
                collection_name,
            )
            for chunk in chunks:
                chunk["collection"] = collection_enum
                raw_chunks.append(chunk)

        total_retrieved = len(raw_chunks)

        # If structured filter returned nothing, fall back to dense search scoped
        # to section_type=eligibility.  Crucially we KEEP any card_id filter from
        # the caller so we do not pull in chunks from unrelated cards.  We also
        # keep the income_threshold_inr constraint when one was found — the dense
        # fallback is only meant to handle cards whose ingested metadata lacks the
        # numeric field, not to bypass the eligibility gate entirely.
        if not raw_chunks and income_inr is not None:
            logger.debug(
                "eligibility_structured_filter_empty",
                reason="no cards matched income_threshold_inr filter; falling back to dense search",
                income_inr=income_inr,
            )

            # Re-use all_conditions assembled above (already includes section_type
            # + income_threshold_inr + any caller card_id filter).  Drop only the
            # income_threshold_inr leg so cards without the field are surfaced, but
            # retain the card_id and section_type legs.
            fallback_conditions: list[Dict[str, Any]] = [
                cond for cond in all_conditions
                if not (isinstance(cond, dict) and "income_threshold_inr" in cond)
            ]
            if len(fallback_conditions) == 0:
                fallback_filter: Dict[str, Any] = {}
            elif len(fallback_conditions) == 1:
                fallback_filter = fallback_conditions[0]
            else:
                fallback_filter = {"$and": fallback_conditions}

            fb_results = self.vector_store.query_text(
                query_text=query.query_text,
                collection_names=collection_names,
                n_results=query.top_k,
                where=fallback_filter if fallback_filter else None,
            )
            logger.debug("fallback_filter", filter=fallback_filter, caller_filter=caller_filter)

            for collection_name, chunks in fb_results.items():
                collection_enum = next(
                    (c for c in collections if (c.value if hasattr(c, "value") else str(c)) == collection_name),
                    collection_name,
                )
                for chunk in chunks:
                    chunk["collection"] = collection_enum
                    raw_chunks.append(chunk)
            total_retrieved = len(raw_chunks)

        filtered_chunks = self._relevance_filtering(
            raw_chunks, query.min_similarity, query.include_expired
        )
        total_filtered = total_retrieved - len(filtered_chunks)

        ranked_chunks = self._authority_aware_ranking(
            filtered_chunks,
            query.semantic_weight,
            query.authority_weight,
            query.recency_weight,
        )

        deduplicated_chunks, total_deduplicated = self._deduplication(ranked_chunks)
        primary_chunks, context_chunks, conflicts = resolve_conflicts(deduplicated_chunks)
        completeness_score, missing_dimensions = self._completeness_scoring(
            primary_chunks, query.card_ids
        )

        final_primary = primary_chunks[:query.top_k]
        oldest_verification, freshness_days = self._calculate_freshness(final_primary)

        return RetrievalResult(
            query=query,
            retrieved_at=datetime.utcnow(),
            primary_chunks=final_primary,
            context_chunks=context_chunks,
            conflicts=conflicts,
            has_conflicts=len(conflicts) > 0,
            completeness_score=completeness_score,
            missing_dimensions=missing_dimensions,
            has_knowledge_gaps=completeness_score < 70,
            oldest_verification=oldest_verification,
            data_freshness_days=freshness_days,
            total_retrieved=total_retrieved,
            total_filtered=total_filtered,
            total_deduplicated=total_deduplicated,
        )

    @staticmethod
    def _extract_income_inr(query_text: str) -> Optional[int]:
        """
        Parse an annual income in INR from natural-language query text.

        Handles: "₹6 LPA", "6 lpa", "₹6,00,000", "50k per month", "6 lakhs".
        Monthly figures (k suffix without lpa/lakh context) are annualised × 12.
        Lakh figures are multiplied by 100,000.
        Returns None if no parseable figure is found.
        """
        text_lower = query_text.lower()
        match = _INCOME_EXTRACT.search(text_lower)
        if not match:
            return None

        # Group 1: amount with suffix (6 LPA / 6 lakhs / 50k)
        # Group 2: bare large rupee amount after ₹/Rs (₹6,00,000)
        if match.group(2) is not None:
            # Bare ₹ amount — treat as full rupee value
            try:
                return int(match.group(2).replace(",", ""))
            except ValueError:
                return None

        raw_num = match.group(1).replace(",", "")
        try:
            num = float(raw_num)
        except ValueError:
            return None

        suffix = match.group(0)[len(match.group(1)):].strip().lower().lstrip("₹").strip()

        if "cr" in suffix or "crore" in suffix:
            return int(num * 10_000_000)
        if "k" in suffix and "lpa" not in suffix and "lakh" not in suffix:
            # e.g. "60k per month" — annualise
            return int(num * 1_000 * 12)
        if "lpa" in suffix or "lakh" in suffix or "l.p.a" in suffix:
            return int(num * 100_000)

        # Bare number — if < 1000 assume it's in lakhs (e.g. user typed "6" meaning ₹6L)
        if num < 1000:
            return int(num * 100_000)
        # Already a full rupee figure
        return int(num)

    # ------------------------------------------------------------------
    # Retrieval steps
    # ------------------------------------------------------------------

    def _multi_collection_retrieval(
        self,
        query: RetrievalQuery,
    ) -> List[Dict[str, Any]]:
        """Execute semantic query against multiple collections."""
        collections = query.collections or list(CollectionName)
        metadata_filter = self._build_metadata_filter(query)
        collection_names = [c.value if hasattr(c, "value") else str(c) for c in collections]

        results_by_collection = self.vector_store.query_text(
            query_text=query.query_text,
            collection_names=collection_names,
            n_results=query.top_k,
            where=metadata_filter,
        )

        all_chunks = []
        for collection_name, chunks in results_by_collection.items():
            collection_enum = next(
                (c for c in collections if (c.value if hasattr(c, "value") else str(c)) == collection_name),
                collection_name,
            )
            for chunk in chunks:
                chunk["collection"] = collection_enum
                all_chunks.append(chunk)

        return all_chunks

    def _build_metadata_filter(self, query: RetrievalQuery) -> Dict[str, Any]:
        """Build ChromaDB where-clause from query parameters."""
        conditions = []

        if query.card_ids:
            conditions.append({"card_id": {"$in": query.card_ids}})
        if query.issuer:
            conditions.append({"issuer": query.issuer})
        if query.co_brand_partner:
            conditions.append({"co_brand_partner": query.co_brand_partner})
        if query.card_family:
            conditions.append({"card_family": query.card_family})
        if query.topic_primary:
            # Also match on section_type for documents ingested with new schema
            conditions.append({"$or": [
                {"topic_primary": query.topic_primary},
                {"section_type": query.topic_primary},
            ]})
        if query.benefit_category:
            conditions.append({"benefit_category": query.benefit_category})
        if query.max_authority_tier:
            conditions.append({"authority_tier": {"$lte": query.max_authority_tier}})

        # NOTE: expiry_date is stored as ISO string — ChromaDB $gte/$lte does
        # not support strings, so expiry filtering happens in _relevance_filtering.

        if not conditions:
            return {}
        elif len(conditions) == 1:
            return conditions[0]
        else:
            return {"$and": conditions}

    def _relevance_filtering(
        self,
        chunks: List[Dict[str, Any]],
        min_similarity: float,
        include_expired: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Filter by similarity threshold and optionally remove expired chunks.

        expiry_date is stored as an ISO string ("none" or "YYYY-MM-DD").
        ChromaDB $gte/$lte only supports int/float, so we filter in Python.
        """
        today = datetime.utcnow().date().isoformat()
        result = []
        for chunk in chunks:
            if chunk.get("similarity", 0.0) < min_similarity:
                continue
            if not include_expired:
                expiry = chunk.get("metadata", {}).get("expiry_date", "none")
                if expiry and expiry != "none" and expiry < today:
                    continue
            result.append(chunk)
        return result

    def _authority_aware_ranking(
        self,
        chunks: List[Dict[str, Any]],
        semantic_weight: float,
        authority_weight: float,
        recency_weight: float,
    ) -> List[RetrievedChunk]:
        """
        Re-rank chunks by composite score:
        composite = (semantic × w1) + (authority × w2) + (recency × w3)
        """
        ranked = []

        for chunk in chunks:
            metadata = chunk.get("metadata", {})

            authority_tier_raw = metadata.get("authority_tier", 6)
            if isinstance(authority_tier_raw, str):
                tier_map = {
                    "TIER_1_ISSUER_OFFICIAL": 1,
                    "TIER_2_AGGREGATOR_VERIFIED": 2,
                    "TIER_3_COMMUNITY_VERIFIED": 3,
                    "TIER_4_BLOG_ARTICLE": 4,
                    "TIER_5_SOCIAL_MEDIA": 5,
                    "TIER_6_UNVERIFIED": 6,
                }
                authority_tier = tier_map.get(authority_tier_raw, 6)
            else:
                authority_tier = int(authority_tier_raw)

            effective_date_str = metadata.get("effective_date", "1970-01-01")

            semantic_score = chunk.get("similarity", 0.0)
            authority_score = 1.0 / authority_tier
            recency_score = self._calculate_recency_score(effective_date_str)

            # Normalize authority to 0-1 (tier 1 = 1.0, tier 6 ≈ 0.167)
            authority_score_normalized = (authority_score - (1.0 / 6)) / (1.0 - (1.0 / 6))

            composite_score = (
                semantic_score * semantic_weight
                + authority_score_normalized * authority_weight
                + recency_score * recency_weight
            )

            section_type = metadata.get("section_type", "")
            content_layer = metadata.get("content_layer", "card_fact")

            retrieved_chunk = RetrievedChunk(
                chunk_id=chunk.get("id", chunk.get("chunk_id", "unknown")),
                collection=chunk["collection"],
                content=chunk.get("text", chunk.get("content", "")),
                card_id=metadata.get("card_id", "unknown"),
                card_name=metadata.get("card_name", "Unknown"),
                issuer=metadata.get("issuer", "Unknown"),
                source_url=metadata.get("source_url", ""),
                authority_tier=authority_tier,
                topic_primary=metadata.get("topic_primary", section_type or "unknown"),
                section_type=section_type,
                content_layer=content_layer,
                effective_date=effective_date_str,
                last_verified=metadata.get("last_verified", "1970-01-01"),
                metadata=metadata,
                semantic_similarity=semantic_score,
                authority_score=authority_score_normalized,
                recency_score=recency_score,
                composite_score=composite_score,
            )

            ranked.append(retrieved_chunk)

        ranked.sort(key=lambda x: x.composite_score, reverse=True)
        return ranked

    def _calculate_recency_score(self, effective_date_str: str) -> float:
        """
        Recency score from effective date.
        Score = 1 / (1 + days_old / 365). Recent = 1.0, 1-year-old = 0.5.
        """
        try:
            effective_date = datetime.fromisoformat(effective_date_str).date()
            today = datetime.utcnow().date()
            days_old = (today - effective_date).days
            score = 1.0 / (1.0 + days_old / 365.0)
            return max(0.0, min(1.0, score))
        except (ValueError, AttributeError):
            return 0.1

    def _deduplication(
        self,
        chunks: List[RetrievedChunk],
    ) -> Tuple[List[RetrievedChunk], int]:
        """Remove duplicate chunk_ids, keeping highest-ranked."""
        seen_ids: set[str] = set()
        deduplicated = []
        removed_count = 0

        for chunk in chunks:
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                deduplicated.append(chunk)
            else:
                removed_count += 1

        return deduplicated, removed_count

    def _completeness_scoring(
        self,
        chunks: List[RetrievedChunk],
        card_ids: Optional[List[str]],
    ) -> Tuple[int, List[str]]:
        """
        Score how many expected section_type dimensions are covered.
        Uses section_type (new schema) falling back to topic_primary (legacy).
        """
        expected_dimensions = [
            "fees",
            "rewards",
            "lounge",
            "travel",
            "milestone",
            "eligibility",
            "insurance",
        ]

        covered_dimensions: set[str] = set()
        for chunk in chunks:
            dim = chunk.section_type or chunk.topic_primary
            if dim in expected_dimensions:
                covered_dimensions.add(dim)

        if not expected_dimensions:
            return 100, []

        score = int((len(covered_dimensions) / len(expected_dimensions)) * 100)
        missing = [d for d in expected_dimensions if d not in covered_dimensions]
        return score, missing

    def _calculate_freshness(
        self,
        chunks: List[RetrievedChunk],
    ) -> Tuple[Optional[str], Optional[int]]:
        """Calculate data freshness from oldest last_verified date."""
        if not chunks:
            return None, None

        oldest_date = None
        oldest_str = None

        for chunk in chunks:
            try:
                verified_date = datetime.fromisoformat(chunk.last_verified).date()
                if oldest_date is None or verified_date < oldest_date:
                    oldest_date = verified_date
                    oldest_str = chunk.last_verified
            except (ValueError, AttributeError):
                continue

        if oldest_date is None:
            return None, None

        today = datetime.utcnow().date()
        days_since = (today - oldest_date).days
        return oldest_str, days_since


# Made with Bob
