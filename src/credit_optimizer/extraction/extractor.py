"""
Fact Extractor

LLM-based structured parsing of retrieved chunks into typed fact objects.
Implements authority-aware extraction with post-extraction hydration.
"""

import json
from typing import Dict, Any, List, Optional
from datetime import datetime
import structlog

from ..retrieval.models import RetrievalResult, RetrievedChunk
from ..llm import LLMProvider
from .models import (
    ExtractedCardFacts,
    EarnRate,
    RedemptionPath,
    Milestone,
    ActiveOffer,
    ExtractionQualityFlags,
)

logger = structlog.get_logger(__name__)


class FactExtractor:
    """
    Extracts structured facts from retrieved chunks using LLM.
    
    Implements authority-aware extraction with co-brand handling
    and post-extraction identity hydration.
    """
    
    def __init__(self, llm_provider: LLMProvider):
        """
        Initialize fact extractor.
        
        Args:
            llm_provider: LLM provider for extraction
        """
        self.llm = llm_provider
        logger.info("fact_extractor_initialized")
    
    def extract(self, retrieval_result: RetrievalResult) -> ExtractedCardFacts:
        """
        Extract structured facts from retrieval result.
        
        Implements the complete extraction pipeline:
        1. Prepare chunks in authority order
        2. Build extraction prompt
        3. Call LLM for structured extraction
        4. Parse LLM response
        5. Hydrate identity from metadata
        6. Calculate quality flags
        
        Args:
            retrieval_result: Result from retrieval engine
            
        Returns:
            Structured card facts ready for optimization
        """
        logger.info(
            "extraction_started",
            primary_chunks=len(retrieval_result.primary_chunks),
            context_chunks=len(retrieval_result.context_chunks),
        )
        
        # Step 1: Prepare chunks in authority order
        ordered_chunks = self._prepare_chunks(retrieval_result)
        
        # Step 2: Build extraction prompt
        prompt = self._build_extraction_prompt(ordered_chunks, retrieval_result)
        
        # Step 3: Call LLM
        logger.debug("calling_llm_for_extraction")
        llm_response = self.llm.generate(
            prompt=prompt,
            temperature=0.0,  # Deterministic extraction
            max_tokens=4000,
        )
        
        # Step 4: Parse LLM response
        extracted_data = self._parse_llm_response(llm_response)
        
        # Step 5: Hydrate identity from metadata
        facts = self._hydrate_identity(extracted_data, retrieval_result)
        
        # Step 6: Calculate quality flags
        facts.quality_flags = self._calculate_quality_flags(
            facts,
            retrieval_result,
        )
        
        logger.info(
            "extraction_complete",
            card_id=facts.card_id,
            earn_rates=len(facts.earn_rates),
            milestones=len(facts.milestones),
            completeness=len(facts.quality_flags.extraction_completeness),
        )
        
        return facts
    
    def _prepare_chunks(
        self,
        retrieval_result: RetrievalResult,
    ) -> List[RetrievedChunk]:
        """
        Prepare chunks in authority order for LLM.
        
        Primary chunks first (sorted by authority tier),
        then context chunks if present.
        
        Args:
            retrieval_result: Retrieval result
            
        Returns:
            Ordered list of chunks
        """
        # Sort primary chunks by authority tier (lower = higher authority)
        primary_sorted = sorted(
            retrieval_result.primary_chunks,
            key=lambda c: c.authority_tier
        )
        
        # Context chunks come after, also sorted by authority
        context_sorted = sorted(
            retrieval_result.context_chunks,
            key=lambda c: c.authority_tier
        )
        
        return primary_sorted + context_sorted
    
    def _build_extraction_prompt(
        self,
        chunks: List[RetrievedChunk],
        retrieval_result: RetrievalResult,
    ) -> str:
        """
        Build the extraction prompt for the LLM.
        
        Includes authority-aware instructions and chunk context.
        
        Args:
            chunks: Ordered chunks
            retrieval_result: Full retrieval result
            
        Returns:
            Complete extraction prompt
        """
        # Build chunk context
        chunk_context = self._format_chunks_for_prompt(
            chunks,
            retrieval_result.context_chunks,
        )
        
        # Build the prompt
        prompt = f"""You are a precise fact extractor for credit card information.

Your task is to extract structured facts from the provided text chunks about a credit card.

CRITICAL RULES:
1. Extract ONLY what is explicitly stated in the text
2. When multiple chunks address the same fact, use the chunk with LOWER authority tier number (Tier 1 is highest authority)
3. For co-brand cards, distinguish between:
   - Issuer earn rates (bank's reward points)
   - Loyalty program earn rates (partner's miles/points)
4. For milestone benefits, classify the benefit_category as one of:
   - bonus_points: Additional reward points
   - free_night_award: Free hotel night certificate
   - status_upgrade: Loyalty program status upgrade
   - voucher: Gift voucher or shopping voucher
   - fee_waiver: Annual fee waiver
   - lounge_access: Airport lounge access
   - travel_insurance: Travel insurance coverage
   - none: Other benefits
5. NEVER infer values not stated in the text
6. Report the effective_date for each extracted fact
7. Include the source chunk_id for traceability

{chunk_context}

OUTPUT FORMAT:
Respond with a JSON object containing:
{{
  "earn_rates": [
    {{
      "category": "category name",
      "points_per_100": number,
      "reward_unit": "unit name",
      "loyalty_program": "program name or null",
      "effective_date": "YYYY-MM-DD",
      "authority_tier": number,
      "source_chunk_id": "chunk_id"
    }}
  ],
  "redemption_paths": [
    {{
      "path_id": "unique_id",
      "description": "description",
      "value_per_point_inr": number,
      "minimum_points": number,
      "conditions": "conditions or null",
      "effective_date": "YYYY-MM-DD",
      "source_chunk_id": "chunk_id"
    }}
  ],
  "milestones": [
    {{
      "milestone_id": "unique_id",
      "spend_threshold_inr": number,
      "benefit_description": "description",
      "benefit_value_inr": number or null,
      "benefit_category": "category from list above",
      "reset_period": "annual|quarterly|monthly|lifetime",
      "effective_date": "YYYY-MM-DD",
      "source_chunk_id": "chunk_id"
    }}
  ],
  "exclusions": ["category1", "category2"],
  "active_offers": [
    {{
      "merchant": "merchant name",
      "discount_description": "description",
      "cap_inr": number or null,
      "valid_until": "YYYY-MM-DD",
      "conditions": "conditions or null",
      "source_chunk_id": "chunk_id"
    }}
  ],
  "annual_fee_inr": number or null,
  "annual_fee_waiver_condition": "condition or null",
  "joining_fee_inr": number or null
}}

Extract the facts now:"""
        
        return prompt
    
    def _format_chunks_for_prompt(
        self,
        chunks: List[RetrievedChunk],
        context_chunks: List[RetrievedChunk],
    ) -> str:
        """
        Format chunks for inclusion in prompt.
        
        Args:
            chunks: All chunks in authority order
            context_chunks: Context chunks (for labeling)
            
        Returns:
            Formatted chunk context string
        """
        context_chunk_ids = {c.chunk_id for c in context_chunks}
        
        formatted = "CREDIT CARD INFORMATION CHUNKS:\n\n"
        
        for i, chunk in enumerate(chunks, 1):
            is_context = chunk.chunk_id in context_chunk_ids
            
            label = "LOWER AUTHORITY — use only if primary chunks do not address this topic" if is_context else "PRIMARY"
            
            formatted += f"""--- Chunk {i} [{label}] ---
Chunk ID: {chunk.chunk_id}
Authority Tier: {chunk.authority_tier} (1=highest, 6=lowest)
Card: {chunk.card_name}
Topic: {chunk.topic_primary}
Effective Date: {chunk.effective_date}
Source: {chunk.source_url}

Content:
{chunk.content}

"""
        
        return formatted
    
    def _parse_llm_response(self, response: str) -> Dict[str, Any]:
        """
        Parse LLM JSON response into dictionary.
        
        Args:
            response: LLM response text
            
        Returns:
            Parsed dictionary
            
        Raises:
            ValueError: If response is not valid JSON
        """
        try:
            # Try to find JSON in response
            # LLM might wrap it in markdown code blocks
            response = response.strip()
            
            if response.startswith("```json"):
                response = response[7:]
            if response.startswith("```"):
                response = response[3:]
            if response.endswith("```"):
                response = response[:-3]
            
            response = response.strip()
            
            data = json.loads(response)
            return data
        except json.JSONDecodeError as e:
            logger.error("llm_response_parse_error", error=str(e), response=response[:200])
            raise ValueError(f"Failed to parse LLM response as JSON: {e}")
    
    def _hydrate_identity(
        self,
        extracted_data: Dict[str, Any],
        retrieval_result: RetrievalResult,
    ) -> ExtractedCardFacts:
        """
        Hydrate card identity from chunk metadata.
        
        This prevents identity hallucination by using ground truth
        metadata instead of LLM output.
        
        Args:
            extracted_data: Parsed LLM output
            retrieval_result: Retrieval result with metadata
            
        Returns:
            ExtractedCardFacts with hydrated identity
        """
        # Get identity from first primary chunk metadata
        if not retrieval_result.primary_chunks:
            raise ValueError("No primary chunks available for identity hydration")
        
        first_chunk = retrieval_result.primary_chunks[0]
        metadata = first_chunk.metadata
        
        # Parse extracted facts
        earn_rates = [
            EarnRate(**rate)
            for rate in extracted_data.get("earn_rates", [])
        ]
        
        redemption_paths = [
            RedemptionPath(**path)
            for path in extracted_data.get("redemption_paths", [])
        ]
        
        milestones = [
            Milestone(**milestone)
            for milestone in extracted_data.get("milestones", [])
        ]
        
        active_offers = [
            ActiveOffer(**offer)
            for offer in extracted_data.get("active_offers", [])
        ]
        
        # Create ExtractedCardFacts with hydrated identity
        facts = ExtractedCardFacts(
            # Identity from metadata (ground truth)
            card_id=metadata.get("card_id", "unknown"),
            card_name=metadata.get("card_name", "Unknown Card"),
            issuer=metadata.get("issuer", "Unknown"),
            card_family=metadata.get("card_family", "none"),
            co_brand_partner=metadata.get("co_brand_partner", "none"),
            co_brand_loyalty_program=metadata.get("co_brand_loyalty_program", "none"),
            reward_currency_type=metadata.get("reward_currency_type", "issuer_points"),
            
            # Extracted facts
            earn_rates=earn_rates,
            redemption_paths=redemption_paths,
            milestones=milestones,
            exclusions=extracted_data.get("exclusions", []),
            active_offers=active_offers,
            
            # Fees
            annual_fee_inr=extracted_data.get("annual_fee_inr"),
            annual_fee_waiver_condition=extracted_data.get("annual_fee_waiver_condition"),
            joining_fee_inr=extracted_data.get("joining_fee_inr"),
            
            # Placeholder quality flags (calculated next)
            quality_flags=ExtractionQualityFlags(
                data_freshness_date=datetime.utcnow().date().isoformat(),
            ),
        )
        
        return facts
    
    def _calculate_quality_flags(
        self,
        facts: ExtractedCardFacts,
        retrieval_result: RetrievalResult,
    ) -> ExtractionQualityFlags:
        """
        Calculate extraction quality and completeness flags.
        
        Args:
            facts: Extracted facts
            retrieval_result: Retrieval result
            
        Returns:
            Quality flags
        """
        # Find most recent effective date
        all_dates = []
        
        for rate in facts.earn_rates:
            all_dates.append(rate.effective_date)
        
        for path in facts.redemption_paths:
            all_dates.append(path.effective_date)
        
        for milestone in facts.milestones:
            all_dates.append(milestone.effective_date)
        
        data_freshness_date = max(all_dates) if all_dates else datetime.utcnow().date().isoformat()
        
        # Check for recent updates
        has_recent_update = any(
            chunk.collection.value == "card_updates"
            for chunk in retrieval_result.primary_chunks
        )
        
        # Check for loyalty program updates
        has_loyalty_program_update = any(
            chunk.metadata.get("document_type") == "loyalty_program_document"
            for chunk in retrieval_result.primary_chunks
        )
        
        # Calculate extraction completeness
        extraction_completeness = []
        if facts.earn_rates:
            extraction_completeness.append("earn_rates")
        if facts.redemption_paths:
            extraction_completeness.append("redemption_paths")
        if facts.milestones:
            extraction_completeness.append("milestones")
        if facts.exclusions:
            extraction_completeness.append("exclusions")
        if facts.active_offers:
            extraction_completeness.append("active_offers")
        if facts.annual_fee_inr is not None:
            extraction_completeness.append("fees")
        
        # Expected fact types
        expected_types = [
            "earn_rates",
            "redemption_paths",
            "milestones",
            "exclusions",
            "fees",
        ]
        
        missing_fact_types = [
            t for t in expected_types
            if t not in extraction_completeness
        ]
        
        return ExtractionQualityFlags(
            data_freshness_date=data_freshness_date,
            has_recent_update=has_recent_update,
            has_loyalty_program_update=has_loyalty_program_update,
            extraction_completeness=extraction_completeness,
            has_conflict=retrieval_result.has_conflicts,
            missing_fact_types=missing_fact_types,
        )


# Made with Bob