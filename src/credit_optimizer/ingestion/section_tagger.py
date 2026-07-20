"""
Section-level metadata tagging for the lightweight ingestion path.

PR #3 introduced ``IngestionPipeline._enrich_authority()`` to attach a single
provenance field (``authority_tier``) to document metadata. Every other field
in the 20-field schema that ``RetrievalEngine`` depends on was still falling
back to defaults at retrieval time because ``MetadataTagger`` (which needs
registry ``SourceRecord``/``CardManifest`` objects) was never wired into the
DocumentParser -> SemanticChunker path.

This module provides the equivalent tagging logic for that lightweight path,
deriving real values per chunk from the Markdown section heading and chunk
text. It is intentionally dependency-free (stdlib only) so it can be unit
tested without importing chromadb / sentence-transformers.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Optional

# Controlled vocabulary for the per-chunk ``section_type`` field, derived from
# the Markdown section heading. ``redemption`` is included in addition to the
# core set because the ``redemption_paths`` ChromaDB collection is routed on it
# (see COLLECTION_BY_SECTION_TYPE / IngestionPipeline routing).
SECTION_TYPES = [
    "fees",
    "rewards",
    "lounge",
    "travel",
    "milestone",
    "eligibility",
    "insurance",
    "redemption",
    "pros",
    "cons",
    "competitors",
]

# Ordered heading-keyword rules. The first rule whose keyword appears in the
# lowercased heading wins, so more specific types are listed before broader
# ones (e.g. ``milestone`` before ``rewards``).
_SECTION_HEADING_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("competitors", ("competitor",)),
    ("pros", ("pros",)),
    ("cons", ("cons",)),
    ("milestone", ("milestone", "spend bonus", "spend target", "threshold", "tier")),
    ("redemption", ("redemption", "redeem", "transfer partner", "award chart", "conversion")),
    ("lounge", ("lounge", "airport", "priority pass")),
    ("insurance", ("insurance", "cover", "protection")),
    ("eligibility", ("eligibility", "eligible", "who can apply", "requirement")),
    ("fees", ("fee", "charge", "markup", "surcharge")),
    ("travel", ("travel", "golf", "hotel", "flight", "airline")),
    (
        "rewards",
        (
            "reward",
            "earn",
            "points",
            "cashback",
            "welcome",
            "offer",
            "benefit",
            "currency",
        ),
    ),
]


def infer_section_type(heading: str) -> Optional[str]:
    """
    Map a Markdown section heading to a controlled ``section_type``.

    Returns ``None`` when no rule matches so the caller can leave the field
    unset rather than guessing (per the ingestion contract).
    """
    if not heading:
        return None
    text = heading.lower()
    for section_type, keywords in _SECTION_HEADING_RULES:
        if any(kw in text for kw in keywords):
            return section_type
    return None


def _to_iso_date(value) -> Optional[str]:
    """Coerce a front-matter date value (date/datetime/str) to an ISO string."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text).date().isoformat()
    except ValueError:
        return None


def _parse_inr_amount(raw: str) -> Optional[int]:
    """
    Parse an Indian-format rupee amount into an integer number of rupees.

    Handles grouped digits (``1,00,000``) and the ``lakh`` unit (``8 lakh`` ->
    800000). Returns ``None`` if nothing parseable is found.
    """
    if raw is None:
        return None
    lakh_match = re.search(r"([\d,]+(?:\.\d+)?)\s*lakh", raw, re.IGNORECASE)
    if lakh_match:
        try:
            return int(round(float(lakh_match.group(1).replace(",", "")) * 100_000))
        except ValueError:
            return None
    digit_match = re.search(r"[\d,]{2,}", raw)
    if not digit_match:
        return None
    try:
        return int(digit_match.group(0).replace(",", ""))
    except ValueError:
        return None


def _search_amount(text: str, anchor_pattern: str) -> Optional[int]:
    """
    Find a rupee amount that appears shortly after an anchor phrase.

    ``anchor_pattern`` is a regex matched case-insensitively; the amount is
    read from the window of text immediately following the anchor so unrelated
    figures elsewhere in the chunk are not misattributed.
    """
    match = re.search(anchor_pattern, text, re.IGNORECASE)
    if not match:
        return None
    window = text[match.end(): match.end() + 60]
    return _parse_inr_amount(window)


def parse_annual_fee_inr(text: str) -> Optional[int]:
    return _search_amount(text, r"annual fee\b")


def parse_joining_fee_inr(text: str) -> Optional[int]:
    return _search_amount(text, r"joining fee\b")


def parse_forex_markup_pct(text: str) -> Optional[float]:
    match = re.search(
        r"(?:forex|foreign currency|foreign exchange|markup)[^%\d]{0,40}?"
        r"(\d+(?:\.\d+)?)\s*%",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _parse_lounge_visits(text: str, scope_pattern: str) -> Optional[int]:
    """Parse an integer count of lounge visits for a given scope (domestic/intl)."""
    # Match either "<n> ... <scope> ... lounge" or "<scope> lounge ... <n>".
    patterns = [
        rf"(\d+)\s*(?:complimentary\s+)?{scope_pattern}[^.\n]*?lounge",
        rf"{scope_pattern}[^.\n]*?lounge[^.\n]*?(\d+)",
    ]
    for pat in patterns:
        match = re.search(pat, text, re.IGNORECASE)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                continue
    return None


def parse_lounge_visits_domestic(text: str) -> Optional[int]:
    if "lounge" not in text.lower():
        return None
    return _parse_lounge_visits(text, r"domestic")


def parse_lounge_visits_intl(text: str) -> Optional[int]:
    if "lounge" not in text.lower():
        return None
    return _parse_lounge_visits(text, r"(?:international|intl|overseas)")


def parse_milestone_spend_threshold_inr(text: str) -> Optional[int]:
    """Parse the spend threshold for a milestone from phrasing like 'Spend ₹30,000'."""
    match = re.search(
        r"spend[^₹\dA-Za-z]{0,20}(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d+)?\s*lakh|[\d,]{2,})",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    return _parse_inr_amount(match.group(1))


# Numeric facts promoted out of chunk text into structured metadata. Each
# entry maps a metadata key to (front-matter key or None, text parser).
_NUMERIC_FACTS = [
    ("annual_fee_inr", "annual_fee_inr", parse_annual_fee_inr),
    ("joining_fee_inr", "joining_fee_inr", parse_joining_fee_inr),
    ("forex_markup_pct", "forex_markup_pct", parse_forex_markup_pct),
    ("lounge_visits_domestic", None, parse_lounge_visits_domestic),
    ("lounge_visits_intl", None, parse_lounge_visits_intl),
    ("milestone_spend_threshold_inr", None, parse_milestone_spend_threshold_inr),
]


def _coerce_number(value):
    """Coerce a front-matter value to int/float, or None if not numeric."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    text = str(value).strip().replace(",", "")
    if re.fullmatch(r"\d+", text):
        return int(text)
    if re.fullmatch(r"\d+\.\d+", text):
        return float(text)
    return None


def enrich_chunk_metadata(
    chunk_metadata: dict, doc_metadata: dict, chunk_text: str = ""
) -> dict:
    """
    Populate the schema fields the retriever depends on for a single chunk.

    Sets (only when a real value is available, otherwise leaves unset):
    ``section_type``, ``effective_date``, ``last_verified``, ``expiry_date``
    and the promoted numeric facts. Mutates and returns ``chunk_metadata``.
    """
    heading = chunk_metadata.get("subsection") or chunk_metadata.get("section") or ""
    section_type = infer_section_type(str(heading))
    if section_type:
        chunk_metadata["section_type"] = section_type

    today_iso = datetime.utcnow().date().isoformat()

    effective = _to_iso_date(doc_metadata.get("effective_date")) or _to_iso_date(
        doc_metadata.get("valid_from")
    )
    chunk_metadata["effective_date"] = effective or today_iso

    # last_verified: explicit front matter wins, else the ingestion date.
    chunk_metadata["last_verified"] = (
        _to_iso_date(doc_metadata.get("last_verified")) or today_iso
    )

    # expiry_date: real date for offers, 'none' sentinel otherwise. The sentinel
    # matches the retriever's non-expired filter, which compares expiry_date
    # against today and treats 'none' as never-expiring.
    doc_type = str(doc_metadata.get("document_type", "")).strip().lower()
    if doc_type == "limited_offer":
        expiry = _to_iso_date(doc_metadata.get("expiry_date")) or _to_iso_date(
            doc_metadata.get("valid_until")
        )
        chunk_metadata["expiry_date"] = expiry or "none"
    else:
        chunk_metadata.setdefault("expiry_date", "none")

    for meta_key, fm_key, parser in _NUMERIC_FACTS:
        value = None
        if fm_key is not None and doc_metadata.get(fm_key) is not None:
            value = _coerce_number(doc_metadata.get(fm_key))
        if value is None and chunk_text:
            value = parser(chunk_text)
        if value is not None:
            chunk_metadata[meta_key] = value

    return chunk_metadata


# Per-chunk collection routing. Sections whose ``section_type`` maps here are
# routed to a dedicated collection regardless of the parent document's type;
# everything else falls back to the document-level route.
COLLECTION_BY_SECTION_TYPE = {
    "milestone": "card_milestones",
    "redemption": "redemption_paths",
}

# Document-level routing for types that describe the whole document uniformly.
_COLLECTION_BY_DOC_TYPE = {
    "policy_update": "card_updates",
    "press_release": "card_updates",
    "limited_offer": "merchant_offers",
}


def resolve_collection(chunk_metadata: dict, doc_metadata: dict) -> str:
    """
    Route a chunk to its ChromaDB collection.

    Document-level types that describe the whole document (updates, offers)
    route every chunk uniformly. Otherwise routing is per-section: a chunk's
    ``section_type`` decides its collection, so milestone/redemption sections
    nested inside a ``card_profile`` reach ``card_milestones`` /
    ``redemption_paths`` instead of being trapped in ``card_facts`` because the
    document-level ``document_type`` was ``card_profile``.
    """
    doc_type = str(doc_metadata.get("document_type", "")).strip().lower()
    if doc_type in _COLLECTION_BY_DOC_TYPE:
        return _COLLECTION_BY_DOC_TYPE[doc_type]

    section_type = chunk_metadata.get("section_type")
    if section_type in COLLECTION_BY_SECTION_TYPE:
        return COLLECTION_BY_SECTION_TYPE[section_type]

    return "card_facts"
