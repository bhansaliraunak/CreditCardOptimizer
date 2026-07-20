"""
Retrieval Engine

Authority-aware, conflict-detecting retrieval from the knowledge store.
Implements the 8-step retrieval strategy from the architecture.
"""

from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
import structlog

from ..vector_store import VectorStore, CollectionName
from ..registry.store import RegistryStore
from .models import (
    RetrievalQuery,
    RetrievalResult,
    RetrievedChunk,
    ConflictInfo,
)

logger = structlog.get_logger(__name__)


class RetrievalEngine:
    """
    Authority-aware retrieval engine.
    
    Implements multi-collection search with composite ranking,
    conflict detection, and completeness scoring.
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        registry_store: RegistryStore,
    ):
        """
        Initialize retrieval engine.
        
        Args:
            vector_store: Vector store for semantic search
            registry_store: Registry store for card metadata
        """
        self.vector_store = vector_store
        self.registry_store = registry_store
        
        logger.info("retrieval_engine_initialized")
    
    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        """
        Execute complete retrieval pipeline.
        
        Implements the 8-step retrieval strategy:
        1. Query formulation (done by caller)
        2. Multi-collection retrieval
        3. Relevance filtering
        4. Authority-aware ranking
        5. Deduplication
        6. Conflict detection
        7. Completeness scoring
        8. Final selection
        
        Args:
            query: Retrieval query specification
            
        Returns:
            Complete retrieval result with primary/context chunks,
            conflicts, and completeness metadata
        """
        logger.info(
            "retrieval_started",
            query_text=query.query_text,
            collections=query.collections,
            top_k=query.top_k,
        )
        
        # Step 2: Multi-collection retrieval
        raw_chunks = self._multi_collection_retrieval(query)
        total_retrieved = len(raw_chunks)
        
        logger.debug(
            "multi_collection_retrieval_complete",
            total_chunks=total_retrieved,
        )
        
        # Step 3: Relevance filtering
        filtered_chunks = self._relevance_filtering(raw_chunks, query.min_similarity)
        total_filtered = total_retrieved - len(filtered_chunks)
        
        logger.debug(
            "relevance_filtering_complete",
            kept=len(filtered_chunks),
            filtered=total_filtered,
        )
        
        # Step 4: Authority-aware ranking
        ranked_chunks = self._authority_aware_ranking(
            filtered_chunks,
            query.semantic_weight,
            query.authority_weight,
            query.recency_weight,
        )
        
        logger.debug("authority_ranking_complete", chunks=len(ranked_chunks))
        
        # Step 5: Deduplication
        deduplicated_chunks, total_deduplicated = self._deduplication(ranked_chunks)
        
        logger.debug(
            "deduplication_complete",
            kept=len(deduplicated_chunks),
            removed=total_deduplicated,
        )
        
        # Step 6: Conflict detection
        primary_chunks, context_chunks, conflicts = self._conflict_detection(
            deduplicated_chunks
        )
        
        logger.debug(
            "conflict_detection_complete",
            primary=len(primary_chunks),
            context=len(context_chunks),
            conflicts=len(conflicts),
        )
        
        # Step 7: Completeness scoring
        completeness_score, missing_dimensions = self._completeness_scoring(
            primary_chunks,
            query.card_ids,
        )
        
        logger.debug(
            "completeness_scoring_complete",
            score=completeness_score,
            missing=len(missing_dimensions),
        )
        
        # Step 8: Final selection - take top k from primary chunks
        final_primary = primary_chunks[:query.top_k]
        
        # Calculate data freshness
        oldest_verification, freshness_days = self._calculate_freshness(final_primary)
        
        # Build result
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
            primary_chunks=len(final_primary),
            context_chunks=len(context_chunks),
            conflicts=len(conflicts),
            completeness=completeness_score,
            has_gaps=result.has_knowledge_gaps,
        )
        
        return result
    
    def _multi_collection_retrieval(
        self,
        query: RetrievalQuery,
    ) -> List[Dict[str, Any]]:
        """
        Step 2: Execute semantic query against multiple collections.
        
        Args:
            query: Retrieval query
            
        Returns:
            List of raw chunk dictionaries from vector store
        """
        # Determine which collections to search
        collections = query.collections or list(CollectionName)
        
        # Build metadata filter
        metadata_filter = self._build_metadata_filter(query)
        
        # Query each collection
        all_chunks = []
        
        # Convert CollectionName enums to strings
        collection_names = [c.value if hasattr(c, 'value') else str(c) for c in collections]
        
        # Query vector store
        results_by_collection = self.vector_store.query_text(
            query_text=query.query_text,
            collection_names=collection_names,
            n_results=query.top_k,
            where=metadata_filter,
        )
        
        # Flatten results and add collection info
        for collection_name, chunks in results_by_collection.items():
            # Find the CollectionName enum for this collection
            collection_enum = next(
                (c for c in collections if (c.value if hasattr(c, 'value') else str(c)) == collection_name),
                collection_name
            )
            
            for chunk in chunks:
                chunk["collection"] = collection_enum
                all_chunks.append(chunk)
        
        return all_chunks
    
    def _build_metadata_filter(self, query: RetrievalQuery) -> Dict[str, Any]:
        """
        Build metadata filter dictionary from query parameters.
        
        Args:
            query: Retrieval query
            
        Returns:
            Metadata filter dictionary for vector store
        """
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
            conditions.append({"topic_primary": query.topic_primary})
        
        if query.benefit_category:
            conditions.append({"benefit_category": query.benefit_category})
        
        if query.max_authority_tier:
            conditions.append({"authority_tier": {"$lte": query.max_authority_tier}})
        
        if not query.include_expired:
            # Filter out expired chunks
            today = datetime.utcnow().date().isoformat()
            conditions.append({"expiry_date": {"$gte": today}})
        
        # Return empty dict if no conditions, single condition directly, or wrap multiple in $and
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
    ) -> List[Dict[str, Any]]:
        """
        Step 3: Filter chunks below minimum similarity threshold.
        
        Args:
            chunks: Raw chunks from vector store
            min_similarity: Minimum cosine similarity threshold
            
        Returns:
            Filtered chunks above threshold
        """
        return [
            chunk for chunk in chunks
            if chunk.get("similarity", 0.0) >= min_similarity
        ]
    
    def _authority_aware_ranking(
        self,
        chunks: List[Dict[str, Any]],
        semantic_weight: float,
        authority_weight: float,
        recency_weight: float,
    ) -> List[RetrievedChunk]:
        """
        Step 4: Re-rank chunks by composite score.
        
        composite = (semantic × w1) + (authority × w2) + (recency × w3)
        
        Args:
            chunks: Filtered chunks
            semantic_weight: Weight for semantic similarity
            authority_weight: Weight for authority
            recency_weight: Weight for recency
            
        Returns:
            Ranked list of RetrievedChunk objects
        """
        ranked = []
        
        for chunk in chunks:
            # Extract metadata
            metadata = chunk.get("metadata", {})
            
            # Handle authority_tier - can be int or string enum
            authority_tier_raw = metadata.get("authority_tier", 6)
            if isinstance(authority_tier_raw, str):
                # Map string enum to integer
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
            
            # Calculate component scores
            semantic_score = chunk.get("similarity", 0.0)
            authority_score = 1.0 / authority_tier  # Lower tier = higher score
            recency_score = self._calculate_recency_score(effective_date_str)
            
            # Normalize authority score to 0-1 range (tier 1 = 1.0, tier 6 = 0.167)
            authority_score_normalized = (authority_score - (1.0/6)) / (1.0 - (1.0/6))
            
            # Calculate composite score
            composite_score = (
                semantic_score * semantic_weight +
                authority_score_normalized * authority_weight +
                recency_score * recency_weight
            )
            
            # Create RetrievedChunk
            retrieved_chunk = RetrievedChunk(
                chunk_id=chunk.get("id", chunk.get("chunk_id", "unknown")),
                collection=chunk["collection"],
                content=chunk.get("text", chunk.get("content", "")),
                card_id=metadata.get("card_id", "unknown"),
                card_name=metadata.get("card_name", "Unknown"),
                issuer=metadata.get("issuer", "Unknown"),
                source_url=metadata.get("source_url", ""),
                authority_tier=authority_tier,
                topic_primary=metadata.get("topic_primary", "unknown"),
                section_type=metadata.get("section_type", ""),
                effective_date=effective_date_str,
                last_verified=metadata.get("last_verified", "1970-01-01"),
                metadata=metadata,
                semantic_similarity=semantic_score,
                authority_score=authority_score_normalized,
                recency_score=recency_score,
                composite_score=composite_score,
            )
            
            ranked.append(retrieved_chunk)
        
        # Sort by composite score (descending)
        ranked.sort(key=lambda x: x.composite_score, reverse=True)
        
        return ranked
    
    def _calculate_recency_score(self, effective_date_str: str) -> float:
        """
        Calculate recency score from effective date.
        
        Newer dates get higher scores. Score decays over time.
        
        Args:
            effective_date_str: ISO date string
            
        Returns:
            Recency score between 0 and 1
        """
        try:
            effective_date = datetime.fromisoformat(effective_date_str).date()
            today = datetime.utcnow().date()
            days_old = (today - effective_date).days
            
            # Decay function: score = 1 / (1 + days/365)
            # Recent (0 days) = 1.0, 1 year old = 0.5, 2 years = 0.33
            score = 1.0 / (1.0 + days_old / 365.0)
            
            return max(0.0, min(1.0, score))
        except (ValueError, AttributeError):
            # Invalid date, return low score
            return 0.1
    
    def _deduplication(
        self,
        chunks: List[RetrievedChunk],
    ) -> Tuple[List[RetrievedChunk], int]:
        """
        Step 5: Remove duplicate chunk_ids, keeping highest-ranked.
        
        Args:
            chunks: Ranked chunks
            
        Returns:
            Tuple of (deduplicated chunks, number removed)
        """
        seen_ids = set()
        deduplicated = []
        removed_count = 0
        
        for chunk in chunks:
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                deduplicated.append(chunk)
            else:
                removed_count += 1
        
        return deduplicated, removed_count
    
    def _conflict_detection(
        self,
        chunks: List[RetrievedChunk],
    ) -> Tuple[List[RetrievedChunk], List[RetrievedChunk], List[ConflictInfo]]:
        """
        Step 6: Detect conflicts between sources.

        For each (card_id, section_type) pair, if multiple chunks exist
        from different authority tiers, mark as conflict and move
        lower-authority chunks to context set.

        Grouping is keyed on the per-chunk ``section_type`` written during
        ingestion. Previously this used ``topic_primary``, which the ingestion
        path never populated — so every chunk carried the same null/"unknown"
        value and all of a card's chunks collapsed into a single group. That
        made unrelated sections look like conflicts and could demote a newer
        update in favour of an older, higher-authority chunk from a different
        topic. Falling back to ``topic_primary`` keeps behaviour sane for any
        chunk that predates section tagging.

        Args:
            chunks: Deduplicated chunks

        Returns:
            Tuple of (primary chunks, context chunks, conflict info list)
        """
        # Group chunks by (card_id, section_type)
        groups: Dict[Tuple[str, str], List[RetrievedChunk]] = defaultdict(list)

        for chunk in chunks:
            section = chunk.section_type or chunk.topic_primary
            key = (chunk.card_id, section)
            groups[key].append(chunk)
        
        primary_chunks = []
        context_chunks = []
        conflicts = []
        
        for (card_id, topic), group_chunks in groups.items():
            if len(group_chunks) == 1:
                # No conflict, add to primary
                primary_chunks.append(group_chunks[0])
            else:
                # Multiple chunks for same (card, topic)
                # Check if they have different authority tiers
                authority_tiers = set(c.authority_tier for c in group_chunks)
                
                if len(authority_tiers) > 1:
                    # Conflict detected!
                    # Sort by authority (lower tier number = higher authority)
                    group_chunks.sort(key=lambda x: x.authority_tier)
                    
                    # Keep highest authority in primary
                    primary = group_chunks[0]
                    primary_chunks.append(primary)
                    
                    # Move others to context and log conflicts
                    for conflicting in group_chunks[1:]:
                        context_chunks.append(conflicting)
                        
                        conflict = ConflictInfo(
                            card_id=card_id,
                            topic=topic,
                            primary_chunk_id=primary.chunk_id,
                            primary_authority=primary.authority_tier,
                            conflicting_chunk_id=conflicting.chunk_id,
                            conflicting_authority=conflicting.authority_tier,
                            description=(
                                f"Conflict on {card_id} {topic}: "
                                f"Tier {primary.authority_tier} vs Tier {conflicting.authority_tier}"
                            ),
                        )
                        conflicts.append(conflict)
                else:
                    # Same authority tier, no conflict
                    # Add all to primary (they're complementary)
                    primary_chunks.extend(group_chunks)
        
        return primary_chunks, context_chunks, conflicts
    
    def _completeness_scoring(
        self,
        chunks: List[RetrievedChunk],
        card_ids: Optional[List[str]],
    ) -> Tuple[int, List[str]]:
        """
        Step 7: Calculate completeness score.
        
        Checks which expected topic dimensions have coverage.
        
        Args:
            chunks: Primary chunks
            card_ids: Card IDs being queried (None = all cards)
            
        Returns:
            Tuple of (completeness score 0-100, list of missing dimensions)
        """
        # Expected topic dimensions (from architecture)
        expected_dimensions = [
            "earn_rates",
            "redemption_paths",
            "milestones",
            "exclusions",
            "fees",
            "lounge_benefits",
            "insurance_benefits",
            "offers",
            "eligibility",
        ]
        
        # Get covered dimensions from chunks
        covered_dimensions = set()
        for chunk in chunks:
            topic = chunk.topic_primary
            if topic in expected_dimensions:
                covered_dimensions.add(topic)
        
        # Calculate score
        if not expected_dimensions:
            return 100, []
        
        coverage_count = len(covered_dimensions)
        total_count = len(expected_dimensions)
        score = int((coverage_count / total_count) * 100)
        
        # Find missing dimensions
        missing = [d for d in expected_dimensions if d not in covered_dimensions]
        
        return score, missing
    
    def _calculate_freshness(
        self,
        chunks: List[RetrievedChunk],
    ) -> Tuple[Optional[str], Optional[int]]:
        """
        Calculate data freshness from chunks.
        
        Args:
            chunks: Primary chunks
            
        Returns:
            Tuple of (oldest verification date ISO string, days since)
        """
        if not chunks:
            return None, None
        
        # Find oldest last_verified date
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
        
        # Calculate days since
        today = datetime.utcnow().date()
        days_since = (today - oldest_date).days
        
        return oldest_str, days_since


# Made with Bob
