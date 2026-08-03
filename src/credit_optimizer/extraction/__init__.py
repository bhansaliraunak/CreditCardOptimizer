"""
Fact Extraction Module

Two implementations exist in this package:
- fact_extractor.py / fact_schema.py  — the LIVE path used by reasoning/engine.py.
  FactExtractor here is async, takes (card_id, retrieval_result), self-initialises
  the LLM, and produces fact_schema.ExtractedCardFacts.
- extractor.py / models.py — an UNUSED parallel implementation that requires an
  explicit llm_provider constructor argument and produces models.ExtractedCardFacts.
  Nothing in the live call graph (cli.py → engine.py) references this path.

Public imports here intentionally expose the LIVE types so that any external
module doing `from credit_optimizer.extraction import FactExtractor` gets the
correct class rather than the dead-code one.
"""

from .fact_schema import (
    ExtractedCardFacts,
    EarnRate,
    RedemptionValue,
    MilestoneRule,
    RewardExclusion,
    ActiveOffer,
)
from .fact_extractor import FactExtractor

__all__ = [
    "ExtractedCardFacts",
    "EarnRate",
    "RedemptionValue",
    "MilestoneRule",
    "RewardExclusion",
    "ActiveOffer",
    "FactExtractor",
]

# Made with Bob
