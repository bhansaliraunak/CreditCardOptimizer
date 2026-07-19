"""
Broad-query detection and clarifying questions.

Per the tiering guidelines, generic recommendation requests ("best travel
card?", "which card should I get?") must NOT trigger an immediate specific
recommendation. Instead the assistant asks follow-up questions to build a user
profile, then recommends only once enough is known.

This module is dependency-free so it can be reused by the intent extractor, the
conversation manager, and the orchestrator without pulling in heavy stacks.
"""

from __future__ import annotations

import re
from typing import List, Optional


# Clarifying questions cover the eight profiling dimensions in the guidelines.
CLARIFYING_QUESTIONS: List[str] = [
    "What is your primary goal? (Travel, cashback, rewards, dining, fuel, etc.)",
    "Approximately how much do you spend on your credit card annually?",
    "Are you comfortable paying an annual fee? If yes, what is your preferred fee range?",
    "Do you prefer a Lifetime Free card?",
    "How often do you travel? (Domestic / International / Rarely)",
    "Which airlines, hotels, or travel ecosystems do you use most?",
    "Are lounge access, reward transfers, hotel benefits, or low forex markup more important to you?",
    "Do you already own any credit cards? If yes, which ones?",
]


# Phrases that signal a broad "help me choose" query rather than a specific one.
_BROAD_PATTERNS = [
    r"\bbest\b.*\bcard\b",
    r"\bwhich card\b",
    r"\bwhat card\b",
    r"\bwhich (credit )?card should i (get|buy|apply|choose|pick)\b",
    r"\brecommend\b.*\bcard\b",
    r"\bsuggest\b.*\bcard\b",
    r"\bgood card\b",
    r"\btop card\b",
    r"\bcard for me\b",
]

_BROAD_REGEX = [re.compile(p, re.IGNORECASE) for p in _BROAD_PATTERNS]

# Card-identifying tokens: if the user names a specific card, the query is no
# longer broad even if it contains "best"/"recommend".
_SPECIFIC_CARD_HINTS = [
    "millennia", "atlas", "magnus", "regalia", "amex", "platinum",
    "infinia", "diners", "ace", "cashback", "smartearn", "vistara",
    "marriott", "travel one", "travelone",
]


def is_broad_query(text: str, mentioned_card_ids: Optional[List[str]] = None) -> bool:
    """
    Return True if the query is a broad recommendation request.

    A query is broad when it asks for a "best"/"which"/"recommend" card but does
    not pin down a specific card (either via ``mentioned_card_ids`` or a card
    name in the text).
    """
    if not text:
        return False

    if mentioned_card_ids:
        return False

    lowered = text.lower()
    if any(hint in lowered for hint in _SPECIFIC_CARD_HINTS):
        return False

    return any(regex.search(lowered) for regex in _BROAD_REGEX)


def has_sufficient_profile(
    *,
    primary_goal_known: bool = False,
    annual_spend_known: bool = False,
    fee_tolerance_known: bool = False,
    signals_present: int = 0,
    min_signals: int = 2,
) -> bool:
    """
    Decide whether enough profile information exists to recommend.

    We require the primary goal plus at least one budget/fee signal, OR a
    minimum number of distinct profile signals overall. This keeps the assistant
    from recommending off a single vague sentence while not endlessly
    interrogating a user who already shared a rich profile.
    """
    if primary_goal_known and (annual_spend_known or fee_tolerance_known):
        return True
    return signals_present >= min_signals


def build_clarifying_message(
    intro: Optional[str] = None,
    questions: Optional[List[str]] = None,
) -> str:
    """Format the clarifying questions into a user-facing message."""
    questions = questions or CLARIFYING_QUESTIONS
    intro = intro or (
        "To recommend the right card I need a little more about you. "
        "Could you share the following?"
    )
    lines = [intro, ""]
    for i, question in enumerate(questions, 1):
        lines.append(f"{i}. {question}")
    return "\n".join(lines)
