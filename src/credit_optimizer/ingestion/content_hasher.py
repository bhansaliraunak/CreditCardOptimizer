"""
Content Hasher

Generates deterministic SHA-256 hashes of content for change detection.
Handles:
- Text normalization for consistent hashing
- Hash comparison for change detection
- Support for both text and binary content
"""

import hashlib
import re
from typing import Union
import structlog

logger = structlog.get_logger(__name__)


class ContentHasher:
    """Generates deterministic content hashes for change detection."""
    
    def __init__(self):
        """Initialize content hasher."""
        logger.info("content_hasher_initialized")
    
    def _normalize_text(self, text: str) -> str:
        """
        Normalize text for consistent hashing.
        
        Normalization steps:
        1. Convert to lowercase
        2. Normalize whitespace (multiple spaces/newlines -> single)
        3. Remove leading/trailing whitespace
        4. Sort lines (optional, for order-independent hashing)
        
        Args:
            text: Text to normalize
            
        Returns:
            Normalized text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Normalize whitespace
        text = re.sub(r"\s+", " ", text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def hash_text(self, text: str, normalize: bool = True) -> str:
        """
        Generate SHA-256 hash of text content.
        
        Args:
            text: Text content to hash
            normalize: Whether to normalize text before hashing
            
        Returns:
            Hexadecimal hash string
        """
        if normalize:
            text = self._normalize_text(text)
        
        # Generate hash
        hash_obj = hashlib.sha256(text.encode("utf-8"))
        hash_hex = hash_obj.hexdigest()
        
        logger.debug(
            "text_hashed",
            text_length=len(text),
            hash=hash_hex[:16] + "...",  # Log first 16 chars
        )
        
        return hash_hex
    
    def hash_binary(self, data: bytes) -> str:
        """
        Generate SHA-256 hash of binary content.
        
        Args:
            data: Binary content to hash
            
        Returns:
            Hexadecimal hash string
        """
        hash_obj = hashlib.sha256(data)
        hash_hex = hash_obj.hexdigest()
        
        logger.debug(
            "binary_hashed",
            data_length=len(data),
            hash=hash_hex[:16] + "...",
        )
        
        return hash_hex
    
    def hash_content(self, content: Union[str, bytes], normalize: bool = True) -> str:
        """
        Generate SHA-256 hash of content (text or binary).
        
        Args:
            content: Content to hash (str or bytes)
            normalize: Whether to normalize text before hashing (ignored for binary)
            
        Returns:
            Hexadecimal hash string
        """
        if isinstance(content, bytes):
            return self.hash_binary(content)
        else:
            return self.hash_text(content, normalize=normalize)
    
    def has_changed(self, content: Union[str, bytes], previous_hash: str, normalize: bool = True) -> bool:
        """
        Check if content has changed compared to previous hash.
        
        Args:
            content: Current content
            previous_hash: Previous content hash
            normalize: Whether to normalize text before hashing
            
        Returns:
            True if content has changed, False otherwise
        """
        current_hash = self.hash_content(content, normalize=normalize)
        changed = current_hash != previous_hash
        
        if changed:
            logger.info(
                "content_changed",
                previous_hash=previous_hash[:16] + "...",
                current_hash=current_hash[:16] + "...",
            )
        else:
            logger.debug("content_unchanged", hash=current_hash[:16] + "...")
        
        return changed
    
    def compare_hashes(self, hash1: str, hash2: str) -> bool:
        """
        Compare two hashes for equality.
        
        Args:
            hash1: First hash
            hash2: Second hash
            
        Returns:
            True if hashes are equal, False otherwise
        """
        return hash1 == hash2
    
    def hash_multiple(self, contents: list[Union[str, bytes]], normalize: bool = True) -> list[str]:
        """
        Generate hashes for multiple content items.
        
        Args:
            contents: List of content items to hash
            normalize: Whether to normalize text before hashing
            
        Returns:
            List of hexadecimal hash strings
        """
        hashes = []
        for i, content in enumerate(contents):
            hash_hex = self.hash_content(content, normalize=normalize)
            hashes.append(hash_hex)
            logger.debug(
                "content_hashed",
                index=i,
                hash=hash_hex[:16] + "...",
            )
        
        logger.info("multiple_contents_hashed", count=len(contents))
        return hashes
    
    def verify_hash(self, content: Union[str, bytes], expected_hash: str, normalize: bool = True) -> bool:
        """
        Verify that content matches expected hash.
        
        Args:
            content: Content to verify
            expected_hash: Expected hash value
            normalize: Whether to normalize text before hashing
            
        Returns:
            True if content matches expected hash, False otherwise
        """
        actual_hash = self.hash_content(content, normalize=normalize)
        matches = actual_hash == expected_hash
        
        if not matches:
            logger.warning(
                "hash_verification_failed",
                expected=expected_hash[:16] + "...",
                actual=actual_hash[:16] + "...",
            )
        else:
            logger.debug("hash_verified", hash=actual_hash[:16] + "...")
        
        return matches

# Made with Bob
