"""
Authority Validator

Validates chunk metadata for consistency and correctness.
Ensures authority tiers match source types and dates are valid.
"""

from datetime import datetime
from typing import List, Optional
import structlog

from .models import DocumentChunk
from ..registry.authority_tiers import (
    AuthorityTier,
    TOPIC_TAGS,
    SPEND_CATEGORIES,
    BENEFIT_TYPES,
    BENEFIT_CATEGORIES,
)

logger = structlog.get_logger(__name__)


class ValidationError(Exception):
    """Raised when chunk validation fails."""
    pass


class AuthorityValidator:
    """Validates chunk metadata for correctness."""
    
    def __init__(self, strict_mode: bool = False):
        """
        Initialize authority validator.
        
        Args:
            strict_mode: If True, raises exceptions on validation failures.
                        If False, logs warnings and returns validation results.
        """
        self.strict_mode = strict_mode
        logger.info("authority_validator_initialized", strict_mode=strict_mode)
    
    def _validate_authority_tier(self, chunk: DocumentChunk) -> Optional[str]:
        """
        Validate that authority tier matches source type.
        
        Args:
            chunk: Document chunk to validate
            
        Returns:
            Error message if invalid, None if valid
        """
        metadata = chunk.metadata
        
        # Map source types to expected authority tiers
        source_type_to_tier = {
            'official_bank_document': [1, 2],  # MITC or TNC
            'loyalty_program_document': [1, 2],
            'press_release': [4],
            'established_journalism': [5],
            'community_report': [6],
        }
        
        expected_tiers = source_type_to_tier.get(metadata.source_type)
        if expected_tiers and metadata.authority_tier not in expected_tiers:
            return f"Authority tier {metadata.authority_tier} does not match source type {metadata.source_type} (expected {expected_tiers})"
        
        return None
    
    def _validate_effective_date(self, chunk: DocumentChunk) -> Optional[str]:
        """
        Validate effective date is present and not in the future.
        
        Args:
            chunk: Document chunk to validate
            
        Returns:
            Error message if invalid, None if valid
        """
        metadata = chunk.metadata
        
        if metadata.effective_date == 'none':
            return "Effective date is missing"
        
        try:
            effective_dt = datetime.fromisoformat(metadata.effective_date)
            now = datetime.utcnow()
            
            # For base policies, effective date should not be in the future
            if metadata.document_type == 'base_policy' and effective_dt > now:
                return f"Effective date {metadata.effective_date} is in the future for base policy"
        except ValueError:
            return f"Invalid effective date format: {metadata.effective_date}"
        
        return None
    
    def _validate_card_identity(self, chunk: DocumentChunk) -> Optional[str]:
        """
        Validate card identity fields are consistent.
        
        Args:
            chunk: Document chunk to validate
            
        Returns:
            Error message if invalid, None if valid
        """
        metadata = chunk.metadata
        
        # Check required fields are not empty
        if not metadata.card_id or metadata.card_id == 'none':
            return "Card ID is missing"
        if not metadata.card_name or metadata.card_name == 'none':
            return "Card name is missing"
        if not metadata.issuer or metadata.issuer == 'none':
            return "Issuer is missing"
        
        # Check network is valid
        valid_networks = ['visa', 'mastercard', 'amex', 'rupay']
        if metadata.card_network not in valid_networks:
            return f"Invalid card network: {metadata.card_network}"
        
        # Check reward currency type is valid
        valid_currencies = ['issuer_points', 'co_brand_loyalty_points', 'cashback']
        if metadata.reward_currency_type not in valid_currencies:
            return f"Invalid reward currency type: {metadata.reward_currency_type}"
        
        return None
    
    def _validate_topic_tags(self, chunk: DocumentChunk) -> Optional[str]:
        """
        Validate topic tags are from controlled vocabulary.
        
        Args:
            chunk: Document chunk to validate
            
        Returns:
            Error message if invalid, None if valid
        """
        metadata = chunk.metadata
        
        # Check primary topic
        if metadata.topic_primary not in TOPIC_TAGS:
            return f"Invalid primary topic: {metadata.topic_primary}"
        
        # Check topic tags
        tags = [t.strip() for t in metadata.topic_tags.split(',') if t.strip()]
        for tag in tags:
            if tag not in TOPIC_TAGS:
                return f"Invalid topic tag: {tag}"
        
        # Check spend categories
        if metadata.spend_categories != 'all':
            categories = [c.strip() for c in metadata.spend_categories.split(',') if c.strip()]
            for category in categories:
                if category not in SPEND_CATEGORIES:
                    return f"Invalid spend category: {category}"
        
        # Check benefit type
        if metadata.benefit_type not in BENEFIT_TYPES:
            return f"Invalid benefit type: {metadata.benefit_type}"
        
        # Check benefit category
        if metadata.benefit_category not in BENEFIT_CATEGORIES:
            return f"Invalid benefit category: {metadata.benefit_category}"
        
        return None
    
    def _validate_collection_assignment(self, chunk: DocumentChunk) -> Optional[str]:
        """
        Validate collection assignment is appropriate for metadata.
        
        Args:
            chunk: Document chunk to validate
            
        Returns:
            Error message if invalid, None if valid
        """
        valid_collections = [
            'card_facts',
            'card_updates',
            'card_milestones',
            'redemption_paths',
            'merchant_offers',
        ]
        
        if chunk.collection_name not in valid_collections:
            return f"Invalid collection name: {chunk.collection_name}"
        
        # Validate collection matches document type
        metadata = chunk.metadata
        
        if metadata.document_type == 'policy_update' and chunk.collection_name != 'card_updates':
            return f"Policy update should be in card_updates collection, not {chunk.collection_name}"
        
        if metadata.document_type == 'limited_offer' and chunk.collection_name != 'merchant_offers':
            return f"Limited offer should be in merchant_offers collection, not {chunk.collection_name}"
        
        if metadata.topic_primary == 'milestones' and chunk.collection_name not in ['card_milestones', 'card_facts']:
            return f"Milestone content should be in card_milestones or card_facts, not {chunk.collection_name}"
        
        return None
    
    def validate_chunk(self, chunk: DocumentChunk) -> tuple[bool, List[str]]:
        """
        Validate a chunk's metadata.
        
        Args:
            chunk: Document chunk to validate
            
        Returns:
            Tuple of (is_valid, list_of_errors)
        """
        errors = []
        
        # Run all validations
        validations = [
            self._validate_authority_tier,
            self._validate_effective_date,
            self._validate_card_identity,
            self._validate_topic_tags,
            self._validate_collection_assignment,
        ]
        
        for validation_func in validations:
            error = validation_func(chunk)
            if error:
                errors.append(error)
        
        is_valid = len(errors) == 0
        
        if not is_valid:
            logger.warning(
                "chunk_validation_failed",
                chunk_id=chunk.chunk_id,
                errors=errors,
            )
            
            if self.strict_mode:
                raise ValidationError(f"Chunk validation failed: {'; '.join(errors)}")
        else:
            logger.debug("chunk_validated", chunk_id=chunk.chunk_id)
        
        return is_valid, errors
    
    def validate_chunks(self, chunks: List[DocumentChunk]) -> tuple[List[DocumentChunk], List[tuple[DocumentChunk, List[str]]]]:
        """
        Validate multiple chunks.
        
        Args:
            chunks: List of chunks to validate
            
        Returns:
            Tuple of (valid_chunks, invalid_chunks_with_errors)
        """
        valid_chunks = []
        invalid_chunks = []
        
        for chunk in chunks:
            is_valid, errors = self.validate_chunk(chunk)
            if is_valid:
                valid_chunks.append(chunk)
            else:
                invalid_chunks.append((chunk, errors))
        
        logger.info(
            "chunks_validated",
            total=len(chunks),
            valid=len(valid_chunks),
            invalid=len(invalid_chunks),
        )
        
        return valid_chunks, invalid_chunks

# Made with Bob
