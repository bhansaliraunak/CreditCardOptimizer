"""
Tests for fee-tier and category classification and the broad-query /
clarifying-question flow, per the credit-card tiering guidelines.

These import the classification and clarifying_questions modules directly.
Both are dependency-free (stdlib only), so they run without the vector-store
stack that the rest of the package pulls in.
"""

import importlib.util
from pathlib import Path

# These two modules are intentionally dependency-free. Load them directly from
# their file paths so the tests run without importing the package's heavy
# retrieval/vector-store stack (chromadb, sentence-transformers, etc.), which is
# pulled in by the parent packages' __init__ chains.
_SRC = Path(__file__).resolve().parents[1] / "src" / "credit_optimizer"


def _load(module_name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(
        module_name, _SRC / relative_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_classification = _load("_cco_classification", "classification.py")
_clarifying = _load("_cco_clarifying", "conversation/clarifying_questions.py")

CardCategory = _classification.CardCategory
FeeTier = _classification.FeeTier
acceptable_fee_tiers = _classification.acceptable_fee_tiers
classify_category = _classification.classify_category
classify_fee_tier = _classification.classify_fee_tier
filter_by_category = _classification.filter_by_category
filter_by_fee_tier = _classification.filter_by_fee_tier
is_fee_waiver_eligible = _classification.is_fee_waiver_eligible
strip_gst = _classification.strip_gst

CLARIFYING_QUESTIONS = _clarifying.CLARIFYING_QUESTIONS
build_clarifying_message = _clarifying.build_clarifying_message
has_sufficient_profile = _clarifying.has_sufficient_profile
is_broad_query = _clarifying.is_broad_query


# ---------------------------------------------------------------------------
# Fee tier boundaries
# ---------------------------------------------------------------------------


class TestFeeTierBoundaries:
    def test_zero_fee_is_tier_0(self):
        assert classify_fee_tier(0, 0) == FeeTier.TIER_0
        assert classify_fee_tier(None, None) == FeeTier.TIER_0

    def test_tier_1_upper_bound_inclusive(self):
        assert classify_fee_tier(0, 1) == FeeTier.TIER_1
        assert classify_fee_tier(0, 1000) == FeeTier.TIER_1

    def test_tier_2_boundaries(self):
        assert classify_fee_tier(0, 1001) == FeeTier.TIER_2
        assert classify_fee_tier(0, 3000) == FeeTier.TIER_2

    def test_tier_3_boundaries(self):
        assert classify_fee_tier(0, 3001) == FeeTier.TIER_3
        assert classify_fee_tier(0, 7500) == FeeTier.TIER_3

    def test_tier_4_boundaries(self):
        assert classify_fee_tier(0, 7501) == FeeTier.TIER_4
        assert classify_fee_tier(0, 20000) == FeeTier.TIER_4

    def test_tier_5_above_20000(self):
        assert classify_fee_tier(0, 20001) == FeeTier.TIER_5
        assert classify_fee_tier(0, 50000) == FeeTier.TIER_5

    def test_uses_max_of_joining_and_annual(self):
        # Larger of the two fees decides the tier.
        assert classify_fee_tier(10000, 500) == FeeTier.TIER_4
        assert classify_fee_tier(500, 10000) == FeeTier.TIER_4

    def test_gst_stripped_before_classifying(self):
        # ₹1180 including 18% GST == ₹1000 base -> Tier 1 (not Tier 2).
        assert classify_fee_tier(0, 1180, includes_gst=True) == FeeTier.TIER_1
        # Without stripping, the same figure would land in Tier 2.
        assert classify_fee_tier(0, 1180, includes_gst=False) == FeeTier.TIER_2

    def test_strip_gst_math(self):
        assert round(strip_gst(1180.0), 2) == 1000.0
        assert strip_gst(0) == 0.0

    def test_tier_ordering(self):
        assert FeeTier.TIER_0.order < FeeTier.TIER_5.order
        assert [t.order for t in FeeTier] == [0, 1, 2, 3, 4, 5]


# ---------------------------------------------------------------------------
# Category classification
# ---------------------------------------------------------------------------


class TestCategoryClassification:
    def test_co_brand_partner_overrides(self):
        assert (
            classify_category(card_name="Vistara", co_brand_partner="Vistara")
            == CardCategory.CO_BRANDED
        )

    def test_cashback_from_currency_type(self):
        assert (
            classify_category(card_name="Some Card", reward_currency_type="cashback")
            == CardCategory.CASHBACK
        )

    def test_fuel_keywords(self):
        assert classify_category(card_name="BPCL Fuel Card") == CardCategory.FUEL

    def test_travel_keywords(self):
        assert classify_category(card_name="Axis Atlas Travel Card") == CardCategory.TRAVEL

    def test_lifestyle_keywords(self):
        assert (
            classify_category(card_name="Swiggy Dining Card") == CardCategory.LIFESTYLE
        )

    def test_business_keywords(self):
        assert classify_category(card_name="Corporate Business Card") == CardCategory.BUSINESS

    def test_defaults_to_rewards(self):
        assert classify_category(card_name="Mystery Card") == CardCategory.REWARDS

    def test_issuer_points_currency_does_not_force_rewards(self):
        # "issuer_points" contains "points" but must not out-score a travel name
        # via a substring match (word-boundary matching guards this).
        assert (
            classify_category(
                card_name="Axis Atlas", reward_currency_type="issuer_points"
            )
            == CardCategory.TRAVEL
        )

    def test_exactly_one_category(self):
        result = classify_category(card_name="HDFC Millennia Cashback")
        assert isinstance(result, CardCategory)


# ---------------------------------------------------------------------------
# Fee waiver
# ---------------------------------------------------------------------------


class TestFeeWaiver:
    def test_waiver_condition_present(self):
        assert is_fee_waiver_eligible("Spend ₹3,00,000 in a year") is True

    def test_no_waiver(self):
        assert is_fee_waiver_eligible(None) is False
        assert is_fee_waiver_eligible("") is False
        assert is_fee_waiver_eligible("none") is False
        assert is_fee_waiver_eligible("N/A") is False


# ---------------------------------------------------------------------------
# Filtering helpers
# ---------------------------------------------------------------------------


class _Card:
    def __init__(self, primary_category, fee_tier):
        self.primary_category = primary_category
        self.fee_tier = fee_tier


class TestFilters:
    def test_acceptable_fee_tiers_includes_lower(self):
        tiers = acceptable_fee_tiers(FeeTier.TIER_3)
        assert FeeTier.TIER_0 in tiers
        assert FeeTier.TIER_3 in tiers
        assert FeeTier.TIER_4 not in tiers

    def test_acceptable_fee_tiers_exact(self):
        assert acceptable_fee_tiers(FeeTier.TIER_3, include_lower=False) == [FeeTier.TIER_3]

    def test_filter_by_category(self):
        cards = [
            _Card(CardCategory.TRAVEL, FeeTier.TIER_4),
            _Card(CardCategory.CASHBACK, FeeTier.TIER_1),
        ]
        result = filter_by_category(cards, CardCategory.TRAVEL)
        assert len(result) == 1
        assert result[0].primary_category == CardCategory.TRAVEL

    def test_filter_by_category_none_returns_all(self):
        cards = [_Card(CardCategory.TRAVEL, FeeTier.TIER_4)]
        assert len(filter_by_category(cards, None)) == 1

    def test_filter_by_fee_tier(self):
        cards = [
            _Card(CardCategory.TRAVEL, FeeTier.TIER_1),
            _Card(CardCategory.TRAVEL, FeeTier.TIER_5),
        ]
        result = filter_by_fee_tier(cards, acceptable_fee_tiers(FeeTier.TIER_2))
        assert len(result) == 1
        assert result[0].fee_tier == FeeTier.TIER_1


# ---------------------------------------------------------------------------
# Broad-query detection & clarifying questions
# ---------------------------------------------------------------------------


class TestBroadQuery:
    def test_broad_best_card(self):
        assert is_broad_query("What is the best credit card?") is True

    def test_broad_which_card(self):
        assert is_broad_query("Which card should I get?") is True

    def test_broad_recommend(self):
        assert is_broad_query("Can you recommend a card for me?") is True

    def test_specific_card_named_is_not_broad(self):
        assert is_broad_query("Is the Axis Atlas the best card?") is False

    def test_mentioned_card_ids_makes_it_specific(self):
        assert is_broad_query("best card?", ["hdfc_millennia"]) is False

    def test_non_recommendation_not_broad(self):
        assert is_broad_query("How do milestones work?") is False

    def test_empty_not_broad(self):
        assert is_broad_query("") is False


class TestClarifyingQuestions:
    def test_eight_questions(self):
        assert len(CLARIFYING_QUESTIONS) == 8

    def test_build_message_lists_questions(self):
        msg = build_clarifying_message()
        for question in CLARIFYING_QUESTIONS:
            assert question in msg

    def test_sufficient_with_goal_and_budget(self):
        assert has_sufficient_profile(
            primary_goal_known=True, annual_spend_known=True
        ) is True

    def test_sufficient_with_goal_and_fee(self):
        assert has_sufficient_profile(
            primary_goal_known=True, fee_tolerance_known=True
        ) is True

    def test_insufficient_with_goal_only(self):
        assert has_sufficient_profile(primary_goal_known=True) is False

    def test_sufficient_with_enough_signals(self):
        assert has_sufficient_profile(signals_present=2) is True

    def test_insufficient_with_one_signal(self):
        assert has_sufficient_profile(signals_present=1) is False
