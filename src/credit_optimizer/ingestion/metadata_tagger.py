"""
Metadata Tagger

Assigns complete 20-field metadata schema to each chunk.
Sources metadata from document structure, source records, and inference.
"""

from datetime import datetime
from typing import Dict, Any, Optional
import hashlib
import structlog

from .models import DocumentChunk, ChunkMetadata, ParsedDocument
from ..registry.models import SourceRecord, CardManifest
from ..registry.authority_tiers import (
    AuthorityTier,
    TOPIC_TAGS,
    SPEND_CATEGORIES,
    BENEFIT_TYPES,
    BENEFIT_CATEGORIES,
)

logger = structlog.get_logger(__name__)


class MetadataTagger:
    """Tags chunks with complete metadata schema."""
    
    def __init__(self):
        """Initialize metadata tagger."""
        logger.info("metadata_tagger_initialized")
    
    def _infer_topic_from_text(self, text: str, section_title: str = "") -> str:
        """
        Infer primary topic from text content and section title.
        
        Args:
            text: Chunk text
            section_title: Section title if available
            
        Returns:
            Primary topic string
        """
        combined = (section_title + " " + text).lower()
        
        # Topic keywords mapping
        topic_keywords = {
            'earn_rates': ['earn', 'reward', 'points', 'cashback', 'accelerated', 'bonus points'],
            'redemption_paths': ['redeem', 'transfer', 'partner', 'award', 'conversion', 'miles'],
            'milestones': ['milestone', 'threshold', 'anniversary', 'spend target', 'tier'],
            'exclusions': ['exclusion', 'excluded', 'not eligible', 'does not apply'],
            'fees': ['fee', 'charge', 'annual', 'joining', 'renewal', 'cost'],
            'lounge_benefits': ['lounge', 'airport', 'priority pass', 'access'],
            'insurance_benefits': ['insurance', 'cover', 'protection', 'claim'],
            'offers': ['offer', 'discount', 'promotion', 'deal', 'limited time'],
            'eligibility': ['eligibility', 'eligible', 'requirement', 'criteria', 'qualify'],
        }
        
        # Score each topic
        scores = {}
        for topic, keywords in topic_keywords.items():
            score = sum(1 for kw in keywords if kw in combined)
            if score > 0:
                scores[topic] = score
        
        # Return highest scoring topic, or default
        if scores:
            return max(scores.items(), key=lambda x: x[1])[0]
        return 'card_comparison'  # Default
    
    def _infer_topic_tags(self, text: str, primary_topic: str) -> str:
        """
        Infer topic tags from text content.
        
        Args:
            text: Chunk text
            primary_topic: Primary topic
            
        Returns:
            Comma-separated topic tags
        """
        text_lower = text.lower()
        tags = [primary_topic]  # Always include primary topic
        
        # Check for each possible tag
        for tag in TOPIC_TAGS:
            if tag == primary_topic:
                continue
            # Simple keyword matching
            if tag.replace('_', ' ') in text_lower:
                tags.append(tag)
        
        return ','.join(tags[:5])  # Limit to 5 tags
    
    def _infer_spend_categories(self, text: str) -> str:
        """
        Infer applicable spend categories from text.
        
        Args:
            text: Chunk text
            
        Returns:
            Comma-separated spend categories
        """
        text_lower = text.lower()
        categories = []
        
        for category in SPEND_CATEGORIES:
            # Check if category mentioned in text
            if category.replace('_', ' ') in text_lower:
                categories.append(category)
        
        return ','.join(categories) if categories else 'all'
    
    def _infer_benefit_type(self, primary_topic: str, text: str) -> str:
        """
        Infer benefit type from topic and text.
        
        Args:
            primary_topic: Primary topic
            text: Chunk text
            
        Returns:
            Benefit type string
        """
        text_lower = text.lower()
        
        # Map topics to benefit types
        topic_to_benefit = {
            'earn_rates': 'rewards',
            'redemption_paths': 'rewards',
            'milestones': 'rewards',
            'lounge_benefits': 'lounge',
            'insurance_benefits': 'insurance',
            'offers': 'lifestyle',
        }
        
        if primary_topic in topic_to_benefit:
            return topic_to_benefit[primary_topic]
        
        # Check text for benefit type keywords
        for benefit_type in BENEFIT_TYPES:
            if benefit_type in text_lower:
                return benefit_type
        
        return 'rewards'  # Default
    
    def _infer_benefit_category(self, text: str, benefit_type: str) -> str:
        """
        Infer benefit category from text and benefit type.
        
        Args:
            text: Chunk text
            benefit_type: Benefit type
            
        Returns:
            Benefit category string
        """
        text_lower = text.lower()
        
        for category in BENEFIT_CATEGORIES:
            if category.replace('_', ' ') in text_lower:
                return category
        
        return 'none'
    
    def _infer_document_type(self, parsed_doc: ParsedDocument, source_record: SourceRecord) -> str:
        """
        Infer document type from parsed document and source record.
        
        Args:
            parsed_doc: Parsed document
            source_record: Source record
            
        Returns:
            Document type string
        """
        # Check metadata hints
        if parsed_doc.metadata_hints.get('is_mitc'):
            return 'base_policy'
        if parsed_doc.metadata_hints.get('is_tnc'):
            return 'base_policy'
        
        # Check source type
        if source_record.source_type == 'mitc_pdf':
            return 'base_policy'
        if source_record.source_type == 'press_release':
            return 'press_release'
        if 'offer' in source_record.source_url.lower():
            return 'limited_offer'
        
        # Default based on authority tier
        if source_record.authority_tier <= 2:
            return 'base_policy'
        elif source_record.authority_tier == 4:
            return 'press_release'
        else:
            return 'community_report'
    
    def _determine_collection(self, metadata: ChunkMetadata) -> str:
        """
        Determine which ChromaDB collection this chunk belongs to.
        
        Args:
            metadata: Chunk metadata
            
        Returns:
            Collection name
        """
        # Collection assignment rules
        if metadata.document_type == 'policy_update':
            return 'card_updates'
        elif metadata.document_type == 'limited_offer':
            return 'merchant_offers'
        elif metadata.topic_primary == 'milestones':
            return 'card_milestones'
        elif metadata.topic_primary == 'redemption_paths':
            return 'redemption_paths'
        else:
            return 'card_facts'
    
    def tag_chunk(
        self,
        chunk_text: str,
        chunk_id: str,
        token_count: int,
        parsed_doc: ParsedDocument,
        source_record: SourceRecord,
        card_manifest: CardManifest,
        section_title: str = "",
    ) -> DocumentChunk:
        """
        Tag a chunk with complete metadata.
        
        Args:
            chunk_text: Chunk text content
            chunk_id: Chunk identifier
            token_count: Token count
            parsed_doc: Parsed document
            source_record: Source record
            card_manifest: Card manifest
            section_title: Section title if available
            
        Returns:
            Complete DocumentChunk object
        """
        # Infer topics
        primary_topic = self._infer_topic_from_text(chunk_text, section_title)
        topic_tags = self._infer_topic_tags(chunk_text, primary_topic)
        spend_categories = self._infer_spend_categories(chunk_text)
        benefit_type = self._infer_benefit_type(primary_topic, chunk_text)
        benefit_category = self._infer_benefit_category(chunk_text, benefit_type)
        
        # Infer document type
        document_type = self._infer_document_type(parsed_doc, source_record)
        
        # Determine dates
        effective_date = source_record.last_checked.isoformat() if source_record.last_checked else datetime.utcnow().isoformat()
        
        # Create metadata
        metadata = ChunkMetadata(
            # Dimension 1 — Identity
            card_id=card_manifest.card_id,
            card_name=card_manifest.card_name,
            issuer=card_manifest.issuer,
            card_family=card_manifest.card_family or 'none',
            card_network=card_manifest.card_network if isinstance(card_manifest.card_network, str) else card_manifest.card_network.value,
            co_brand_partner=card_manifest.co_brand_partner or 'none',
            co_brand_loyalty_program=card_manifest.co_brand_loyalty_program or 'none',
            reward_currency_type=card_manifest.reward_currency_type if isinstance(card_manifest.reward_currency_type, str) else card_manifest.reward_currency_type.value,
            
            # Dimension 2 — Topic
            document_type=document_type,
            topic_primary=primary_topic,
            topic_tags=topic_tags,
            spend_categories=spend_categories,
            benefit_type=benefit_type,
            benefit_category=benefit_category,
            
            # Dimension 3 — Time
            effective_date=effective_date,
            expiry_date='none',  # Would need to be extracted from text
            update_type='none',  # Would need to be determined from document analysis
            severity='none',
            supersedes_doc='none',
            
            # Dimension 4 — Provenance
            source_type=source_record.source_type,
            source_url=source_record.source_url,
            authority_tier=source_record.authority_tier,
            confidence='verified' if source_record.authority_tier <= 2 else 'inferred',
            last_verified=effective_date,
            
            # Cross-cutting
            query_intent=self._infer_query_intent(primary_topic),
        )
        
        # Determine collection
        collection_name = self._determine_collection(metadata)
        
        # Hash content
        content_hash = hashlib.sha256(chunk_text.encode('utf-8')).hexdigest()
        
        # Create chunk
        chunk = DocumentChunk(
            chunk_id=chunk_id,
            text=chunk_text,
            token_count=token_count,
            metadata=metadata,
            content_hash=content_hash,
            collection_name=collection_name,
        )
        
        logger.debug(
            "chunk_tagged",
            chunk_id=chunk_id,
            primary_topic=primary_topic,
            collection=collection_name,
            authority_tier=source_record.authority_tier,
        )
        
        return chunk
    
    def _infer_query_intent(self, primary_topic: str) -> str:
        """
        Infer applicable query intents from primary topic.
        
        Args:
            primary_topic: Primary topic
            
        Returns:
            Comma-separated query intents
        """
        # Map topics to query intents
        topic_to_intents = {
            'earn_rates': ['transaction_optimization', 'card_comparison'],
            'redemption_paths': ['redemption', 'card_comparison'],
            'milestones': ['milestone_advice', 'transaction_optimization'],
            'fees': ['card_comparison', 'acquisition'],
            'offers': ['transaction_optimization'],
            'eligibility': ['acquisition'],
        }
        
        intents = topic_to_intents.get(primary_topic, ['card_comparison'])
        return ','.join(intents)

# Made with Bob
