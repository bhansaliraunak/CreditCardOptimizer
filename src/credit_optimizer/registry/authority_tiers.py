"""
Authority Tier Definitions

Defines the 6-tier authority hierarchy for source credibility.
Authority determines truth when sources conflict.
"""

from enum import IntEnum
from typing import Dict, List
from pydantic import BaseModel


class AuthorityTier(IntEnum):
    """
    Authority tier levels (1 = highest, 6 = lowest).
    
    When two sources describe the same fact differently,
    the more authoritative source wins.
    """
    MITC_PDF = 1              # Most Important Terms & Conditions
    OFFICIAL_TNC_PAGE = 2     # Official bank T&C web pages
    OFFICIAL_PRODUCT_PAGE = 3 # Official bank product pages
    PRESS_RELEASE = 4         # Bank press releases / announcements
    ESTABLISHED_JOURNALISM = 5 # CardExpert, ET Money, Moneycontrol
    COMMUNITY = 6             # Technofino, Reddit India finance


class SourceTypeDefinition(BaseModel):
    """Definition of a source type with its authority tier."""
    
    source_type: str
    authority_tier: AuthorityTier
    description: str
    examples: List[str]
    trust_level: str
    typical_topics: List[str]
    check_frequency_days: int  # How often to re-check this source type


# Authority tier definitions with metadata
AUTHORITY_TIER_DEFINITIONS: Dict[AuthorityTier, SourceTypeDefinition] = {
    AuthorityTier.MITC_PDF: SourceTypeDefinition(
        source_type="official_bank_document",
        authority_tier=AuthorityTier.MITC_PDF,
        description="Most Important Terms & Conditions PDF",
        examples=[
            "HDFC Bank Regalia Gold MITC.pdf",
            "Axis Bank Magnus MITC.pdf",
        ],
        trust_level="Absolute — governs actual card behavior",
        typical_topics=[
            "earn_rates",
            "redemption_paths",
            "fees",
            "exclusions",
            "milestones",
            "eligibility",
        ],
        check_frequency_days=30,  # Monthly
    ),
    
    AuthorityTier.OFFICIAL_TNC_PAGE: SourceTypeDefinition(
        source_type="official_bank_document",
        authority_tier=AuthorityTier.OFFICIAL_TNC_PAGE,
        description="Official bank Terms & Conditions web page",
        examples=[
            "https://www.hdfcbank.com/personal/pay/cards/credit-cards/regalia-gold-credit-card/terms-and-conditions",
            "https://www.axisbank.com/retail/cards/credit-card/atlas-credit-card/terms-and-conditions",
        ],
        trust_level="Authoritative — legally referenced",
        typical_topics=[
            "earn_rates",
            "fees",
            "exclusions",
            "eligibility",
        ],
        check_frequency_days=7,  # Weekly
    ),
    
    AuthorityTier.OFFICIAL_PRODUCT_PAGE: SourceTypeDefinition(
        source_type="official_bank_document",
        authority_tier=AuthorityTier.OFFICIAL_PRODUCT_PAGE,
        description="Official bank product marketing page",
        examples=[
            "https://www.hdfcbank.com/personal/pay/cards/credit-cards/regalia-gold-credit-card",
            "https://www.axisbank.com/retail/cards/credit-card/atlas-credit-card",
        ],
        trust_level="High — marketing-accurate, not legally binding",
        typical_topics=[
            "earn_rates",
            "milestones",
            "lounge_benefits",
            "insurance_benefits",
            "offers",
        ],
        check_frequency_days=7,  # Weekly
    ),
    
    AuthorityTier.PRESS_RELEASE: SourceTypeDefinition(
        source_type="press_release",
        authority_tier=AuthorityTier.PRESS_RELEASE,
        description="Bank press releases and official announcements",
        examples=[
            "https://www.hdfcbank.com/about-us/newsroom/press-releases",
            "https://www.axisbank.com/about-us/press-releases",
        ],
        trust_level="High — best for catching changes early",
        typical_topics=[
            "policy_updates",
            "devaluations",
            "enhancements",
            "new_benefits",
            "offers",
        ],
        check_frequency_days=1,  # Daily
    ),
    
    AuthorityTier.ESTABLISHED_JOURNALISM: SourceTypeDefinition(
        source_type="established_journalism",
        authority_tier=AuthorityTier.ESTABLISHED_JOURNALISM,
        description="Established finance journalism and review sites",
        examples=[
            "https://cardexpert.in/",
            "https://economictimes.indiatimes.com/wealth/credit-cards",
            "https://www.moneycontrol.com/news/business/personal-finance/credit-cards",
        ],
        trust_level="Medium — reliable summaries, not authoritative",
        typical_topics=[
            "card_comparison",
            "policy_updates",
            "devaluations",
            "offers",
        ],
        check_frequency_days=3,  # Every 3 days
    ),
    
    AuthorityTier.COMMUNITY: SourceTypeDefinition(
        source_type="community_report",
        authority_tier=AuthorityTier.COMMUNITY,
        description="Community forums and user reports",
        examples=[
            "https://www.technofino.in/community/",
            "https://www.reddit.com/r/IndiaInvestments/",
        ],
        trust_level="Low — early warning signal, must be verified",
        typical_topics=[
            "policy_updates",
            "devaluations",
            "offers",
            "user_experiences",
        ],
        check_frequency_days=1,  # Daily (for early warnings)
    ),
}


def get_authority_tier_for_source_type(source_type: str) -> AuthorityTier:
    """
    Get the authority tier for a given source type.
    
    Args:
        source_type: The source type string
        
    Returns:
        The corresponding AuthorityTier
        
    Raises:
        ValueError: If source type is not recognized
    """
    for tier, definition in AUTHORITY_TIER_DEFINITIONS.items():
        if definition.source_type == source_type:
            return tier
    
    raise ValueError(f"Unknown source type: {source_type}")


def infer_authority_tier(
    document_type: str,
    source: str = "",
    reference_type: str = "",
) -> int:
    """
    Infer the authority tier for a knowledge-base document from its front matter.

    The lightweight ingestion path (DocumentParser -> SemanticChunker) does not
    attach provenance metadata, so without this the retriever falls back to the
    lowest tier (6) for every chunk and authority-aware ranking collapses. This
    maps a document's type/source to the canonical AuthorityTier scheme so that
    official issuer content outranks derived analysis.

    Args:
        document_type: The document_type front-matter field.
        source: The source URL front-matter field (used to distinguish an
            authoritative MITC/T&C PDF from a marketing product page).
        reference_type: The reference_type field for reference documents.

    Returns:
        An integer authority tier (1 = highest authority, 6 = lowest).
    """
    dt = (document_type or "").strip().lower()
    src = (source or "").strip().lower()

    if dt in ("card_profile", "base_rewards", "base_policy"):
        # An official MITC / T&C / tariff PDF is the most authoritative source.
        if src.endswith(".pdf") and any(
            marker in src for marker in ("mitc", "terms", "tariff", "tnc")
        ):
            return int(AuthorityTier.MITC_PDF)
        # Otherwise treat as an official issuer product page.
        return int(AuthorityTier.OFFICIAL_PRODUCT_PAGE)

    if dt in ("policy_update", "press_release"):
        return int(AuthorityTier.PRESS_RELEASE)

    if dt == "limited_offer":
        return int(AuthorityTier.OFFICIAL_PRODUCT_PAGE)

    if dt == "reference":
        return int(AuthorityTier.ESTABLISHED_JOURNALISM)

    if dt == "optimization":
        # Derived, analyst-style guidance — not issuer-authoritative.
        return int(AuthorityTier.COMMUNITY)

    # Unknown / unverified content.
    return int(AuthorityTier.COMMUNITY)


def get_check_frequency(authority_tier: AuthorityTier) -> int:
    """
    Get the recommended check frequency in days for an authority tier.
    
    Args:
        authority_tier: The authority tier
        
    Returns:
        Number of days between checks
    """
    return AUTHORITY_TIER_DEFINITIONS[authority_tier].check_frequency_days


def get_source_type_description(authority_tier: AuthorityTier) -> str:
    """
    Get the description for a given authority tier.
    
    Args:
        authority_tier: The authority tier
        
    Returns:
        Human-readable description
    """
    return AUTHORITY_TIER_DEFINITIONS[authority_tier].description


# Controlled vocabularies for metadata fields
TOPIC_TAGS = [
    "earn_rates",
    "redemption_paths",
    "milestones",
    "exclusions",
    "fees",
    "lounge_benefits",
    "insurance_benefits",
    "offers",
    "eligibility",
    "card_comparison",
    "policy_updates",
    "devaluations",
    "enhancements",
]

SPEND_CATEGORIES = [
    "dining",
    "groceries",
    "fuel",
    "utilities",
    "travel",
    "entertainment",
    "shopping",
    "insurance",
    "education",
    "healthcare",
    "rent",
    "government",
    "wallet_loads",
    "emi",
    "cash_withdrawal",
]

BENEFIT_TYPES = [
    "rewards",
    "lifestyle",
    "insurance",
    "lounge",
    "loyalty_program",
    "cashback",
]

BENEFIT_CATEGORIES = [
    "bonus_points",
    "free_night_award",
    "status_upgrade",
    "voucher",
    "fee_waiver",
    "lounge_access",
    "travel_insurance",
    "none",
]

DOCUMENT_TYPES = [
    "base_policy",
    "policy_update",
    "limited_offer",
    "press_release",
    "loyalty_program_document",
    "community_report",
]

UPDATE_TYPES = [
    "devaluation",
    "enhancement",
    "fee_change",
    "new_benefit",
    "program_change",
    "none",
]

SEVERITY_LEVELS = [
    "high",
    "medium",
    "low",
    "none",
]

CONFIDENCE_LEVELS = [
    "verified",
    "inferred",
    "community_reported",
]

QUERY_INTENTS = [
    "transaction_optimization",
    "card_comparison",
    "milestone_advice",
    "acquisition",
    "redemption",
    "devaluation_impact",
]

# Made with Bob
