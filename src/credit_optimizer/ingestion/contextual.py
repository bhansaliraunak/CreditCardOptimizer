"""
Contextual retrieval helpers.

Two problems the isolated-chunk baseline had:

1. The Markdown section heading (e.g. "Base earn rates") was stored only in
   metadata and never travelled with the chunk text into the embedding model,
   so a chunk like "4 RP per INR100" lost the heading context that disambiguates
   it at the exact point the embedder sees it.
2. There was no chunk-level context describing *which card / section / tier* the
   text belongs to, so semantically similar lines across cards collided.

This module builds, deterministically from the Phase-1 metadata, a short context
sentence plus the section heading and prepends them to the text that gets
embedded. It is stdlib-only and pure so it can be unit tested independently of
the chunker and embedder.
"""

from __future__ import annotations

from typing import Optional

# Sentinel values Phase-1 tagging uses for "no real value"; treated as missing.
_MISSING = {"", "none", "unknown", "n/a", "na", "null"}


def _clean(value) -> Optional[str]:
    """Return a stripped string, or None if the value is missing/sentinel."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in _MISSING:
        return None
    return text


def _pretty_tier(fee_tier) -> Optional[str]:
    """Normalise a fee-tier value like ``tier_3`` -> ``3`` for display."""
    tier = _clean(fee_tier)
    if tier is None:
        return None
    lowered = tier.lower()
    if lowered.startswith("tier_"):
        return tier[len("tier_"):]
    if lowered.startswith("tier "):
        return tier[len("tier "):]
    return tier


def build_context_prefix(metadata: dict) -> str:
    """
    Build the deterministic contextual retrieval sentence from chunk metadata.

    Target form:
        "This is the {section_type} section of the {card_name} ({issuer})
         credit card profile — {category} category, Tier {fee_tier},
         as of {effective_date}."

    Every field is optional: missing fields are gracefully omitted (e.g. the
    "as of {date}" clause is dropped when ``effective_date`` is unset) rather
    than emitting an empty placeholder. Returns "" if nothing usable exists.
    """
    section_type = _clean(metadata.get("section_type"))
    card_name = _clean(metadata.get("card_name"))
    issuer = _clean(metadata.get("issuer"))
    category = _clean(metadata.get("category"))
    fee_tier = _pretty_tier(metadata.get("fee_tier"))
    effective_date = _clean(metadata.get("effective_date"))

    # Lead clause: describe the section within the card profile.
    section_part = f"the {section_type} section" if section_type else "a section"

    if card_name and issuer:
        card_part = f"the {card_name} ({issuer}) credit card profile"
    elif card_name:
        card_part = f"the {card_name} credit card profile"
    elif issuer:
        card_part = f"a {issuer} credit card profile"
    else:
        card_part = "a credit card profile"

    lead = f"This is {section_part} of {card_part}"

    # Trailing qualifiers, each dropped when its field is missing.
    qualifiers = []
    if category:
        qualifiers.append(f"{category} category")
    if fee_tier:
        qualifiers.append(f"Tier {fee_tier}")
    if effective_date:
        qualifiers.append(f"as of {effective_date}")

    if qualifiers:
        return f"{lead} — {', '.join(qualifiers)}."
    return f"{lead}."


def _heading(metadata: dict) -> Optional[str]:
    """The most specific Markdown heading captured for this chunk, if any."""
    return _clean(metadata.get("subsection")) or _clean(metadata.get("section"))


def contextualize_chunk_text(chunk_text: str, metadata: dict) -> str:
    """
    Produce the text to embed for a chunk.

    Prepends (1) the deterministic context sentence and (2) the actual Markdown
    section heading to the chunk's own text, so both travel into the embedding
    space with the content. The stored document text is left untouched by the
    caller; only the embedded representation is contextualized.
    """
    parts = []
    prefix = build_context_prefix(metadata)
    if prefix:
        parts.append(prefix)
    heading = _heading(metadata)
    if heading:
        parts.append(f"## {heading}")
    parts.append(chunk_text.strip())
    return "\n".join(parts)
