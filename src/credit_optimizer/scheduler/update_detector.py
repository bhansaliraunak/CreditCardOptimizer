"""
Update Detector

Detects and classifies changes in card documents.
Identifies devaluations, enhancements, and other policy changes.
"""

from enum import Enum
from typing import List, Optional, Dict
from datetime import datetime
import logging

from ..ingestion.models import DocumentChunk

logger = logging.getLogger(__name__)


class ChangeType(str, Enum):
    """Types of changes detected in documents."""
    
    DEVALUATION = "devaluation"
    ENHANCEMENT = "enhancement"
    NEW_BENEFIT = "new_benefit"
    FEE_CHANGE = "fee_change"
    MILESTONE_CHANGE = "milestone_change"
    REDEMPTION_CHANGE = "redemption_change"
    EXCLUSION_CHANGE = "exclusion_change"
    OTHER = "other"


class ChangeSeverity(str, Enum):
    """Severity levels for changes."""
    
    CRITICAL = "critical"  # Major devaluation
    HIGH = "high"  # Significant change
    MEDIUM = "medium"  # Moderate change
    LOW = "low"  # Minor change


class DetectedChange:
    """A detected change in card policy."""
    
    def __init__(
        self,
        change_type: ChangeType,
        severity: ChangeSeverity,
        card_id: str,
        description: str,
        effective_date: Optional[datetime] = None,
        old_value: Optional[str] = None,
        new_value: Optional[str] = None,
    ):
        self.change_type = change_type
        self.severity = severity
        self.card_id = card_id
        self.description = description
        self.effective_date = effective_date
        self.old_value = old_value
        self.new_value = new_value
        self.detected_at = datetime.now()


class UpdateDetector:
    """
    Detects and classifies changes in card documents.
    
    Analyzes new chunks to identify policy changes, devaluations,
    and enhancements.
    """
    
    def __init__(self):
        """Initialize update detector."""
        # Keywords for detecting different change types
        self.devaluation_keywords = [
            "devaluation",
            "reduced",
            "decreased",
            "lowered",
            "removed",
            "discontinued",
            "no longer",
            "capped",
            "limited",
        ]
        
        self.enhancement_keywords = [
            "enhancement",
            "increased",
            "improved",
            "added",
            "new benefit",
            "bonus",
            "upgraded",
        ]
    
    def detect_changes(
        self,
        new_chunks: List[DocumentChunk],
        old_chunks: Optional[List[DocumentChunk]] = None,
    ) -> List[DetectedChange]:
        """
        Detect changes between old and new chunks.
        
        Args:
            new_chunks: Newly ingested chunks
            old_chunks: Previous chunks (if available)
            
        Returns:
            List of detected changes
        """
        changes = []
        
        for chunk in new_chunks:
            # Check metadata for explicit change markers
            if chunk.metadata.get("document_type") == "policy_update":
                change = self._analyze_policy_update(chunk)
                if change:
                    changes.append(change)
            
            # Check content for change indicators
            content_changes = self._analyze_content_for_changes(chunk)
            changes.extend(content_changes)
        
        # If old chunks available, do comparison
        if old_chunks:
            comparison_changes = self._compare_chunks(new_chunks, old_chunks)
            changes.extend(comparison_changes)
        
        return changes
    
    def _analyze_policy_update(
        self,
        chunk: DocumentChunk,
    ) -> Optional[DetectedChange]:
        """
        Analyze a policy update chunk.
        
        Args:
            chunk: Chunk marked as policy_update
            
        Returns:
            Detected change if found
        """
        metadata = chunk.metadata
        
        # Extract change information from metadata
        update_type = metadata.get("update_type", "other")
        severity = metadata.get("severity", "medium")
        card_id = metadata.get("card_id", "unknown")
        effective_date_str = metadata.get("effective_date")
        
        # Parse effective date
        effective_date = None
        if effective_date_str:
            try:
                effective_date = datetime.fromisoformat(effective_date_str)
            except ValueError:
                pass
        
        # Map update_type to ChangeType
        change_type_map = {
            "devaluation": ChangeType.DEVALUATION,
            "enhancement": ChangeType.ENHANCEMENT,
            "new_benefit": ChangeType.NEW_BENEFIT,
            "fee_change": ChangeType.FEE_CHANGE,
        }
        change_type = change_type_map.get(update_type, ChangeType.OTHER)
        
        # Map severity
        severity_map = {
            "critical": ChangeSeverity.CRITICAL,
            "high": ChangeSeverity.HIGH,
            "medium": ChangeSeverity.MEDIUM,
            "low": ChangeSeverity.LOW,
        }
        change_severity = severity_map.get(severity, ChangeSeverity.MEDIUM)
        
        # Extract description from chunk text (first 200 chars)
        description = chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text
        
        return DetectedChange(
            change_type=change_type,
            severity=change_severity,
            card_id=card_id,
            description=description,
            effective_date=effective_date,
        )
    
    def _analyze_content_for_changes(
        self,
        chunk: DocumentChunk,
    ) -> List[DetectedChange]:
        """
        Analyze chunk content for change indicators.
        
        Args:
            chunk: Chunk to analyze
            
        Returns:
            List of detected changes
        """
        changes = []
        text_lower = chunk.text.lower()
        card_id = chunk.metadata.get("card_id", "unknown")
        
        # Check for devaluation keywords
        if any(keyword in text_lower for keyword in self.devaluation_keywords):
            changes.append(
                DetectedChange(
                    change_type=ChangeType.DEVALUATION,
                    severity=ChangeSeverity.HIGH,
                    card_id=card_id,
                    description=f"Potential devaluation detected in content",
                )
            )
        
        # Check for enhancement keywords
        elif any(keyword in text_lower for keyword in self.enhancement_keywords):
            changes.append(
                DetectedChange(
                    change_type=ChangeType.ENHANCEMENT,
                    severity=ChangeSeverity.MEDIUM,
                    card_id=card_id,
                    description=f"Potential enhancement detected in content",
                )
            )
        
        # Check for fee changes
        if "fee" in text_lower and any(
            word in text_lower for word in ["increased", "decreased", "changed", "revised"]
        ):
            changes.append(
                DetectedChange(
                    change_type=ChangeType.FEE_CHANGE,
                    severity=ChangeSeverity.HIGH,
                    card_id=card_id,
                    description=f"Fee change detected",
                )
            )
        
        return changes
    
    def _compare_chunks(
        self,
        new_chunks: List[DocumentChunk],
        old_chunks: List[DocumentChunk],
    ) -> List[DetectedChange]:
        """
        Compare new and old chunks to detect changes.
        
        Args:
            new_chunks: New chunks
            old_chunks: Old chunks
            
        Returns:
            List of detected changes
        """
        changes = []
        
        # Group chunks by card_id and fact_type
        new_by_key = self._group_chunks(new_chunks)
        old_by_key = self._group_chunks(old_chunks)
        
        # Find changed keys
        for key, new_chunk in new_by_key.items():
            if key in old_by_key:
                old_chunk = old_by_key[key]
                
                # Compare content
                if new_chunk.text != old_chunk.text:
                    card_id = new_chunk.metadata.get("card_id", "unknown")
                    
                    changes.append(
                        DetectedChange(
                            change_type=ChangeType.OTHER,
                            severity=ChangeSeverity.MEDIUM,
                            card_id=card_id,
                            description=f"Content changed for {key}",
                            old_value=old_chunk.text[:100],
                            new_value=new_chunk.text[:100],
                        )
                    )
        
        return changes
    
    def _group_chunks(
        self,
        chunks: List[DocumentChunk],
    ) -> Dict[str, DocumentChunk]:
        """
        Group chunks by (card_id, fact_type) key.
        
        Args:
            chunks: Chunks to group
            
        Returns:
            Dictionary mapping key to chunk
        """
        grouped = {}
        
        for chunk in chunks:
            card_id = chunk.metadata.get("card_id", "unknown")
            fact_type = chunk.metadata.get("fact_type", "general")
            key = f"{card_id}:{fact_type}"
            grouped[key] = chunk
        
        return grouped
    
    def should_alert(self, change: DetectedChange) -> bool:
        """
        Determine if a change should trigger an alert.
        
        Args:
            change: Detected change
            
        Returns:
            True if alert should be triggered
        """
        # Alert on critical or high severity devaluations
        if change.change_type == ChangeType.DEVALUATION:
            return change.severity in [ChangeSeverity.CRITICAL, ChangeSeverity.HIGH]
        
        # Alert on critical fee changes
        if change.change_type == ChangeType.FEE_CHANGE:
            return change.severity == ChangeSeverity.CRITICAL
        
        return False


# Made with Bob