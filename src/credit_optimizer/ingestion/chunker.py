"""
Semantic Chunker.

Splits document text into chunks that preserve semantic units.
Each chunk gets rich metadata for targeted retrieval.

Chunking strategy for credit card documents:
- Chunk at section headers (## / ### headings)
- Each chunk = one card fact unit (earn rate, milestone, exclusion, etc.)
- Section heading is prepended to the embedded text so "4 RP per ₹100"
  is stored as "Base earn rates — 4 RP per ₹100" (Fix 5 from redesign).

Metadata on every chunk:
- card_id, document_type, effective_date, last_verified, expiry_date
- section_type (controlled vocabulary — previously dead "topic_primary")
- content_layer (card_fact | card_update | reference | offer | strategy)
- content_hash (SHA-256 for change detection)
- Promoted numeric fields for ChromaDB $gte/$lte filtering
"""

import re
import hashlib
from datetime import date
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Section-type inference
# ---------------------------------------------------------------------------

# Maps section heading keywords → controlled section_type vocabulary.
# Checked in order; first match wins.
_SECTION_TYPE_RULES: list[tuple[list[str], str]] = [
    (["fees", "charge", "annual fee", "joining fee", "renewal", "tariff"], "fees"),
    (["reward", "earn", "cashback", "points per", "rp per", "accelerat"], "rewards"),
    (["lounge", "airport access", "priority pass"], "lounge"),
    (["travel benefit", "travel and lifestyle", "travel perk", "travel redempt", "travel position"], "travel"),
    (["milestone", "threshold", "anniversary", "spend bonus", "spend target"], "milestone"),
    (["eligib", "qualify", "criteria", "income", "employment", "age limit"], "eligibility"),
    (["insurance", "protection", "cover", "claim"], "insurance"),
    (["pros", "advantage"], "pros"),
    (["cons", "disadvantage", "limitation"], "cons"),
    (["competitor", "comparison", "vs "], "competitors"),
    (["mitc", "most important terms", "key fact"], "mitc"),
    (["redemption", "transfer partner", "award chart"], "rewards"),
    (["welcome reward", "welcome bonus", "introductory"], "rewards"),
    (["golf", "lifestyle", "dining", "entertainment", "offer", "merchant"], "travel"),
    (["fuel surcharge", "fuel"], "fees"),
    (["serviceable", "city", "cities"], "eligibility"),
    (["application", "apply"], "eligibility"),
    (["shared reference", "reference"], "competitors"),
]

_CONTENT_LAYER_MAP = {
    "card_profile": "card_fact",
    "base_rewards": "card_fact",
    "optimization": "strategy",
    "reference": "reference",
    "policy_update": "card_update",
    "milestone": "card_fact",
    "limited_offer": "offer",
    "redemption": "card_fact",
}

# For promoted numeric fields — pulled from frontmatter keys.
_NUMERIC_FRONTMATTER_KEYS = {
    "annual_fee_inr": int,
    "joining_fee_inr": int,
    "forex_markup_pct": float,
    "lounge_visits_domestic": int,
    "lounge_visits_intl": int,
    "income_threshold_inr": int,
    "milestone_spend_threshold_inr": int,
}


def _infer_section_type(section_heading: str) -> str:
    """Map a section heading to a controlled section_type value."""
    heading_lower = (section_heading or "").lower()
    for keywords, section_type in _SECTION_TYPE_RULES:
        if any(kw in heading_lower for kw in keywords):
            return section_type
    return "fees"  # safe fallback — at least stays out of None


def _extract_promoted_numerics(doc_metadata: dict) -> dict:
    """
    Pull promoted numeric fields out of document frontmatter.

    Only includes keys that are already present and coerceable to the
    correct type — never synthesises values.
    """
    result = {}
    for key, coerce in _NUMERIC_FRONTMATTER_KEYS.items():
        raw = doc_metadata.get(key)
        if raw is None:
            continue
        try:
            result[key] = coerce(raw)
        except (ValueError, TypeError):
            pass
    return result


def _content_hash(text: str) -> str:
    """SHA-256 of the raw chunk text (case-sensitive, no normalisation)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class DocumentChunk:
    text: str
    metadata: dict
    chunk_id: str


class SemanticChunker:
    """
    Structure-aware chunker for credit-card knowledge base documents.

    Changes vs. previous version:
    - section_type is now inferred from the section heading and stored in metadata
    - content_layer is derived from document_type
    - Section heading is prepended to chunk text before embedding (Fix 5)
    - content_hash is stored on every chunk (Fix 6 prerequisite)
    - Promoted numeric fields from frontmatter are carried through (Fix 4)
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self._header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("##", "section"), ("###", "subsection")]
        )
        self._char_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " "],
        )

    def chunk(self, text: str, doc_metadata: dict) -> list[DocumentChunk]:
        """
        Split text into semantic chunks. Each chunk inherits doc_metadata
        plus its own position index, section_type, content_layer, and hash.

        The embedded text is prefixed with the section heading so the
        embedding model sees context like "Base earn rates — 4 RP per ₹100"
        rather than just "4 RP per ₹100" (Fix 5).
        """
        header_chunks = self._header_splitter.split_text(text)

        source_id = doc_metadata.get("source_path", doc_metadata.get("source_url", "unknown"))

        # Promoted numeric fields pulled from frontmatter once per document
        numeric_fields = _extract_promoted_numerics(doc_metadata)

        # content_layer from document_type
        doc_type = str(doc_metadata.get("document_type", "card_profile"))
        content_layer = _CONTENT_LAYER_MAP.get(doc_type, "card_fact")

        # last_verified defaults to effective_date or today
        last_verified = doc_metadata.get("last_verified") or doc_metadata.get(
            "effective_date", date.today().isoformat()
        )

        chunks = []
        chunk_index = 0

        for header_chunk in header_chunks:
            chunk_text = header_chunk.page_content.strip()
            if len(chunk_text) < 50:
                continue

            # The section heading for this chunk (from ## or ### split)
            section_heading = (
                header_chunk.metadata.get("subsection")
                or header_chunk.metadata.get("section")
                or ""
            )

            section_type = _infer_section_type(section_heading)

            # Sub-split long sections
            if len(chunk_text) > 600:
                sub_chunks = self._char_splitter.split_text(chunk_text)
            else:
                sub_chunks = [chunk_text]

            for sub in sub_chunks:
                sub = sub.strip()
                if len(sub) < 30:
                    continue

                # Fix 5: Prepend section heading to embedded text
                if section_heading:
                    embedded_text = f"{section_heading} — {sub}"
                else:
                    embedded_text = sub

                chunk_meta = {
                    **doc_metadata,
                    **header_chunk.metadata,   # section/subsection labels
                    **numeric_fields,          # Fix 4: promoted numerics
                    "section_type": section_type,
                    "content_layer": content_layer,
                    "last_verified": str(last_verified),
                    "expiry_date": str(doc_metadata.get("expiry_date", "none")),
                    "content_hash": _content_hash(sub),  # Fix 6: hash of raw text
                    "chunk_index": chunk_index,
                }

                chunk_id = f"{source_id}::{chunk_index}"
                chunks.append(DocumentChunk(
                    text=embedded_text,   # This is what gets embedded
                    metadata=self._sanitize_metadata(chunk_meta),
                    chunk_id=chunk_id,
                ))
                chunk_index += 1

        return chunks

    def _sanitize_metadata(self, meta: dict) -> dict:
        """ChromaDB requires metadata values to be str, int, float, or bool."""
        return {
            k: str(v) if not isinstance(v, (str, int, float, bool)) else v
            for k, v in meta.items()
            if v is not None
        }

# Made with Bob
