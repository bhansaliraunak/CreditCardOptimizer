"""
Credit-card classification: fee tier and primary category.

Implements the two independent classification dimensions from the project's
credit-card tiering guidelines:

1. Fee Tier   - how premium a card is, based on its joining/annual fee.
2. Category   - what the card is primarily designed for.

This module is intentionally dependency-free (stdlib only) so it can be used
from the data models, the ranker, and the presentation layer without pulling in
the heavy retrieval/vector-store stack.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Iterable, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Fee tier
# ---------------------------------------------------------------------------

# GST currently levied on Indian credit-card fees. The guidelines classify on
# the fee *excluding* GST, so callers holding a GST-inclusive figure can strip
# it via ``strip_gst`` before classifying.
GST_RATE = 0.18


class FeeTier(str, Enum):
    """Fee tier for a card, based on joining/annual fee excluding GST."""

    TIER_0 = "tier_0"  # No Fee / Lifetime Free  -> ₹0
    TIER_1 = "tier_1"  # Basic                   -> up to ₹1,000
    TIER_2 = "tier_2"  # Mass / Core             -> ₹1,001–₹3,000
    TIER_3 = "tier_3"  # Upper Mid / Affluent    -> ₹3,001–₹7,500
    TIER_4 = "tier_4"  # Premium                 -> ₹7,501–₹20,000
    TIER_5 = "tier_5"  # Super Premium / Ultra   -> above ₹20,000

    @property
    def label(self) -> str:
        return _FEE_TIER_LABELS[self]

    @property
    def fee_range_label(self) -> str:
        return _FEE_TIER_RANGE_LABELS[self]

    @property
    def order(self) -> int:
        """Numeric ordering 0..5 (higher = more premium)."""
        return _FEE_TIER_ORDER[self]


_FEE_TIER_LABELS = {
    FeeTier.TIER_0: "No Fee / Lifetime Free",
    FeeTier.TIER_1: "Basic",
    FeeTier.TIER_2: "Mass / Core",
    FeeTier.TIER_3: "Upper Mid / Affluent",
    FeeTier.TIER_4: "Premium",
    FeeTier.TIER_5: "Super Premium / Ultra",
}

_FEE_TIER_RANGE_LABELS = {
    FeeTier.TIER_0: "₹0",
    FeeTier.TIER_1: "Up to ₹1,000",
    FeeTier.TIER_2: "₹1,001–₹3,000",
    FeeTier.TIER_3: "₹3,001–₹7,500",
    FeeTier.TIER_4: "₹7,501–₹20,000",
    FeeTier.TIER_5: "Above ₹20,000",
}

_FEE_TIER_ORDER = {
    FeeTier.TIER_0: 0,
    FeeTier.TIER_1: 1,
    FeeTier.TIER_2: 2,
    FeeTier.TIER_3: 3,
    FeeTier.TIER_4: 4,
    FeeTier.TIER_5: 5,
}

# Upper bounds (inclusive) for tiers 1-4. Anything above the tier-4 bound is
# tier 5; a fee of exactly 0 is tier 0.
_FEE_TIER_UPPER_BOUNDS: List[Tuple[float, FeeTier]] = [
    (1000.0, FeeTier.TIER_1),
    (3000.0, FeeTier.TIER_2),
    (7500.0, FeeTier.TIER_3),
    (20000.0, FeeTier.TIER_4),
]


def strip_gst(fee_including_gst: float, gst_rate: float = GST_RATE) -> float:
    """Return the base fee after removing GST from a GST-inclusive figure."""
    if fee_including_gst <= 0:
        return 0.0
    return fee_including_gst / (1.0 + gst_rate)


def classify_fee_tier(
    joining_fee_inr: Optional[float],
    annual_fee_inr: Optional[float],
    includes_gst: bool = False,
) -> FeeTier:
    """
    Classify a card into exactly one fee tier.

    The representative fee is the larger of the joining and annual fees, since
    that reflects the real entry barrier / audience the card targets. Missing
    values are treated as ₹0.

    Args:
        joining_fee_inr: One-time joining fee (may be None).
        annual_fee_inr: Recurring annual fee (may be None).
        includes_gst: If True, GST is stripped before classifying so the tier
            reflects the fee excluding GST, per the guidelines.
    """
    joining = joining_fee_inr or 0.0
    annual = annual_fee_inr or 0.0
    fee = max(joining, annual)

    if includes_gst:
        fee = strip_gst(fee)

    # Guard against tiny floating-point residue from GST stripping.
    if fee <= 0.5:
        return FeeTier.TIER_0

    for upper_bound, tier in _FEE_TIER_UPPER_BOUNDS:
        if fee <= upper_bound:
            return tier

    return FeeTier.TIER_5


# ---------------------------------------------------------------------------
# Category
# ---------------------------------------------------------------------------


class CardCategory(str, Enum):
    """Primary value proposition of a card."""

    REWARDS = "rewards_general_spending"
    CASHBACK = "cashback_online_shopping"
    TRAVEL = "travel"
    CO_BRANDED = "co_branded"
    LIFESTYLE = "lifestyle_dining_entertainment"
    FUEL = "fuel"
    BUSINESS = "business_corporate_sme"

    @property
    def label(self) -> str:
        return _CATEGORY_LABELS[self]


_CATEGORY_LABELS = {
    CardCategory.REWARDS: "Rewards / General Spending",
    CardCategory.CASHBACK: "Cashback / Online Shopping",
    CardCategory.TRAVEL: "Travel",
    CardCategory.CO_BRANDED: "Co-branded (Airline / Hotel / Retail / Fuel)",
    CardCategory.LIFESTYLE: "Lifestyle / Dining / Entertainment",
    CardCategory.FUEL: "Fuel",
    CardCategory.BUSINESS: "Business / Corporate / SME",
}


# Keyword signals for each category. Ordered lists let us weigh specific
# categories (fuel, travel) ahead of generic ones (rewards) when scoring.
_CATEGORY_KEYWORDS = {
    CardCategory.FUEL: ("fuel", "petrol", "diesel", "hpcl", "bpcl", "ioc", "indianoil"),
    CardCategory.TRAVEL: (
        "travel", "miles", "flight", "airline", "airmiles", "air miles",
        "lounge", "hotel", "forex", "voyage", "atlas", "yatra", "magnus",
    ),
    CardCategory.CASHBACK: ("cashback", "cash back", "online shopping", "e-commerce", "ecommerce"),
    CardCategory.LIFESTYLE: (
        "dining", "restaurant", "entertainment", "movie", "lifestyle",
        "swiggy", "zomato", "bookmyshow",
    ),
    CardCategory.BUSINESS: ("business", "corporate", "sme", "commercial", "biz"),
    CardCategory.CO_BRANDED: ("co-brand", "cobrand", "co brand"),
    CardCategory.REWARDS: ("rewards", "reward points", "points", "general", "everyday"),
}


def classify_category(
    card_name: str = "",
    reward_currency_type: Optional[str] = None,
    co_brand_partner: Optional[str] = None,
    earn_rate_categories: Optional[Iterable[str]] = None,
    text_hints: str = "",
) -> CardCategory:
    """
    Determine a card's single primary category.

    Uses a weighted keyword score over the card name, reward-currency type,
    co-brand partner, earn-rate category names, and any free-text hints. The
    dominant value proposition wins; ties fall back to Rewards / General
    Spending, the safest generic bucket.
    """
    # An explicit co-brand partner is a strong, unambiguous signal.
    if co_brand_partner and co_brand_partner.strip().lower() not in ("", "none", "null"):
        return CardCategory.CO_BRANDED

    haystack_parts = [card_name or "", text_hints or ""]
    if reward_currency_type:
        haystack_parts.append(reward_currency_type)
    if earn_rate_categories:
        haystack_parts.extend(earn_rate_categories)
    haystack = " ".join(haystack_parts).lower()

    if reward_currency_type and "cashback" in reward_currency_type.lower():
        return CardCategory.CASHBACK
    if reward_currency_type and "co_brand" in reward_currency_type.lower():
        return CardCategory.CO_BRANDED

    scores = {category: 0 for category in CardCategory}
    for category, keywords in _CATEGORY_KEYWORDS.items():
        for keyword in keywords:
            # Word-boundary match so generic tokens like "points" don't match
            # inside compound values such as "issuer_points".
            if re.search(rf"\b{re.escape(keyword)}\b", haystack):
                scores[category] += 1

    best_category = max(scores, key=lambda c: scores[c])
    if scores[best_category] == 0:
        return CardCategory.REWARDS
    return best_category


# ---------------------------------------------------------------------------
# Fee waiver
# ---------------------------------------------------------------------------


def is_fee_waiver_eligible(annual_fee_waiver_condition: Optional[str]) -> bool:
    """
    Whether the card's annual fee can be waived on a spend threshold.

    Per the guidelines, waiver eligibility never downgrades the fee tier - it is
    surfaced as a separate flag.
    """
    if not annual_fee_waiver_condition:
        return False
    condition = annual_fee_waiver_condition.strip().lower()
    if condition in ("", "none", "null", "n/a", "na", "not applicable"):
        return False
    return True


# ---------------------------------------------------------------------------
# Filtering / ranking helpers
# ---------------------------------------------------------------------------


def acceptable_fee_tiers(
    max_tier: FeeTier,
    include_lower: bool = True,
) -> List[FeeTier]:
    """
    Return the set of fee tiers acceptable given a user's maximum tolerated tier.

    By default all tiers at or below the user's ceiling are acceptable (a user
    willing to pay a premium fee is still happy with cheaper cards). Set
    ``include_lower=False`` to match only the exact tier.
    """
    if not include_lower:
        return [max_tier]
    return [tier for tier in FeeTier if tier.order <= max_tier.order]


def filter_by_category(cards, category: Optional[CardCategory]):
    """Filter an iterable of objects exposing ``primary_category`` by category.

    ``primary_category`` may be a :class:`CardCategory` or its string value.
    A ``None`` category returns every card unchanged.
    """
    if category is None:
        return list(cards)
    target = category.value if isinstance(category, CardCategory) else str(category)
    return [c for c in cards if _category_value(c) == target]


def filter_by_fee_tier(cards, acceptable: Optional[Iterable[FeeTier]]):
    """Filter an iterable of card objects by an acceptable set of fee tiers."""
    if acceptable is None:
        return list(cards)
    accepted_values = {
        (t.value if isinstance(t, FeeTier) else str(t)) for t in acceptable
    }
    return [c for c in cards if _fee_tier_value(c) in accepted_values]


def _category_value(card) -> Optional[str]:
    value = getattr(card, "primary_category", None)
    if value is None:
        return None
    return value.value if isinstance(value, CardCategory) else str(value)


def _fee_tier_value(card) -> Optional[str]:
    value = getattr(card, "fee_tier", None)
    if value is None:
        return None
    return value.value if isinstance(value, FeeTier) else str(value)
