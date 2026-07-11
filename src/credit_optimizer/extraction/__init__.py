"""
Fact Extraction Module

LLM-based structured parsing of retrieved chunks into typed fact objects.
Implements authority-aware extraction with co-brand handling.
"""

from .models import (
    ExtractedCardFacts,
    EarnRate,
    RedemptionPath,
    Milestone,
    ActiveOffer,
    ExtractionQualityFlags,
)
from .extractor import FactExtractor

__all__ = [
    "ExtractedCardFacts",
    "EarnRate",
    "RedemptionPath",
    "Milestone",
    "ActiveOffer",
    "ExtractionQualityFlags",
    "FactExtractor",
]

# Made with Bob
