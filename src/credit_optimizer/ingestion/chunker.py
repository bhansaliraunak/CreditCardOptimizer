"""
Semantic Chunker.

Splits document text into chunks that preserve semantic units.
Each chunk gets rich metadata for targeted retrieval.

Chunking strategy for credit card documents:
- Chunk at section headers (## / ### headings)
- Each chunk = one card fact unit (earn rate, milestone, exclusion, etc.)
- Section heading is prepended to the embedded text so "4 RP per ₹100"
  is stored as "Base earn rates — 4 RP per ₹100" (Fix 5 from redesign).
- A deterministic contextual prefix is prepended before the heading+text
  (Phase 2, section 2.4) to situate every chunk in its card/section context
  without an LLM call — e.g.:
    "This is the Rewards section of the HSBC TravelOne (HSBC India) credit card
     profile — Travel category, Tier 3, effective 2026-07-19. [chunk text follows]"
- Chunk sizes are measured in tokens (via tiktoken) not characters (Phase 2).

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

try:
    import tiktoken
    _TOKENIZER = tiktoken.get_encoding("cl100k_base")
except Exception:
    _TOKENIZER = None  # Graceful fallback — token sizes degrade to char estimates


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

    # Token thresholds: fact/spec chunks up to 350 tokens; narrative up to 600 tokens.
    # "narrative" section types are optimization notes and strategy content.
    _NARRATIVE_SECTIONS = frozenset({"pros", "cons", "competitors", "strategy"})
    _FACT_TOKEN_MAX = 350      # hard upper bound for fee/reward/eligibility chunks
    _NARRATIVE_TOKEN_MAX = 600 # upper bound for analyst/narrative sections
    _FACT_TOKEN_OVERLAP = 0    # spec recommends zero overlap for fact-dense content
    _NARRATIVE_TOKEN_OVERLAP = 60  # ~10% of 600 tokens

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        # chunk_size / chunk_overlap params kept for API compatibility; the
        # token-aware splitters below override them for new content.
        self._header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("##", "section"), ("###", "subsection")]
        )
        # Character-based fallback splitter (used when tiktoken unavailable)
        self._char_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " "],
        )
        # Token-aware splitters — facts get tight windows, narrative gets looser
        self._fact_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=self._FACT_TOKEN_MAX,
            chunk_overlap=self._FACT_TOKEN_OVERLAP,
            separators=["\n\n", "\n", ". ", " "],
        ) if _TOKENIZER else None
        self._narrative_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=self._NARRATIVE_TOKEN_MAX,
            chunk_overlap=self._NARRATIVE_TOKEN_OVERLAP,
            separators=["\n\n", "\n", ". ", " "],
        ) if _TOKENIZER else None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _token_count(text: str) -> int:
        """Approximate token count; falls back to char count / 4 if no tokenizer."""
        if _TOKENIZER:
            return len(_TOKENIZER.encode(text))
        return len(text) // 4

    @staticmethod
    def _build_context_prefix(doc_metadata: dict, section_type: str) -> str:
        """
        Phase 2 (section 2.4): Deterministic contextual prefix that situates a
        chunk within its parent card/document.  Constructed entirely from
        front-matter fields — no LLM call required.

        Example output:
          "This is the Rewards section of the HSBC TravelOne (HSBC India) credit card
           profile — Travel category, Tier 3, effective 2026-07-19."
        """
        card_name = doc_metadata.get("card_name", "")
        issuer = doc_metadata.get("issuer", "")
        category = doc_metadata.get("category", "")
        fee_tier = doc_metadata.get("fee_tier", "")
        effective_date = doc_metadata.get("effective_date", "")

        parts = []
        if card_name:
            card_part = card_name
            if issuer:
                card_part += f" ({issuer})"
            parts.append(f"This is the {section_type.title()} section of the {card_part} credit card profile")
        if category:
            parts.append(f"{category.replace('_', ' ').title()} category")
        if fee_tier:
            # Normalise fee_tier to a readable form
            tier_str = str(fee_tier).replace("tier_", "Tier ").replace("TIER_", "Tier ")
            parts.append(tier_str)
        if effective_date:
            parts.append(f"effective {effective_date}")

        if not parts:
            return ""
        return " — ".join(parts) + "."

    def chunk(self, text: str, doc_metadata: dict) -> list[DocumentChunk]:
        """
        Split text into semantic chunks. Each chunk inherits doc_metadata
        plus its own position index, section_type, content_layer, and hash.

        The embedded text is constructed as:
          [contextual prefix] [section heading] — [chunk body]

        e.g.: "This is the Rewards section of HSBC TravelOne (HSBC India)
               credit card profile — Travel category, Tier 3, effective 2026-07-19.
               Base earn rates — 4 RP per ₹100"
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

            # Phase 2 (section 2.4): deterministic contextual prefix
            context_prefix = self._build_context_prefix(doc_metadata, section_type)

            # Sub-split long sections using token-aware splitters where available
            token_count = self._token_count(chunk_text)
            is_narrative = section_type in self._NARRATIVE_SECTIONS
            token_limit = self._NARRATIVE_TOKEN_MAX if is_narrative else self._FACT_TOKEN_MAX

            if token_count > token_limit:
                splitter = (
                    (self._narrative_splitter if is_narrative else self._fact_splitter)
                    if _TOKENIZER
                    else self._char_splitter
                )
                sub_chunks = splitter.split_text(chunk_text)
            else:
                sub_chunks = [chunk_text]

            for sub in sub_chunks:
                sub = sub.strip()
                if len(sub) < 30:
                    continue

                # Build embedded text: [context prefix] [heading] — [body]
                # Fix 5: section heading prepended so model sees disambiguated text
                if section_heading:
                    headed_text = f"{section_heading} — {sub}"
                else:
                    headed_text = sub

                if context_prefix:
                    embedded_text = f"{context_prefix} {headed_text}"
                else:
                    embedded_text = headed_text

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
                    "context_prefix": context_prefix,  # stored for debugging/eval
                }

                chunk_id = f"{source_id}::{chunk_index}"
                chunks.append(DocumentChunk(
                    text=embedded_text,   # This is what gets embedded (with prefix)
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
