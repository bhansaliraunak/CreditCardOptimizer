"""
Tests for RAG Phase 2: token-based chunking, per-content-type sizing, table
row-splitting, and the contextual retrieval prefix.

Covers the five Phase-2 changes:
  1. Real token-based chunk sizing (not character counts).
  2. Per-content-type chunk size/overlap tuned via section_type/content_layer.
  3. Table row-level chunking with column headers preserved per row.
  4. Section heading prepended to the embedded chunk text.
  5. Deterministic contextual retrieval prefix (with missing-field fallbacks).

Modules are loaded by file path (following tests/test_metadata_ingestion.py) so
the suite runs without importing the heavy ``credit_optimizer.ingestion``
package __init__ (which eagerly imports the sentence-transformers embedder).
"""

import importlib.util
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "credit_optimizer"


def _load(name: str, relpath: str):
    spec = importlib.util.spec_from_file_location(name, SRC / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tok = _load("_p2_tokenization", "ingestion/tokenization.py")
chunker_mod = _load("_p2_chunker", "ingestion/chunker.py")
contextual = _load("_p2_contextual", "ingestion/contextual.py")

SemanticChunker = chunker_mod.SemanticChunker
count_tokens = tok.count_tokens
build_context_prefix = contextual.build_context_prefix
contextualize_chunk_text = contextual.contextualize_chunk_text


def _prose(sentence: str, repeat: int) -> str:
    return " ".join([sentence] * repeat)


# ==================== Change 1 + 2: token-based, per-type sizing ==========

class TestTokenBasedSizing:
    def test_fact_chunks_within_target_range(self):
        """Fact/spec sections split to <=350 tokens (target band 150-350)."""
        chunker = SemanticChunker()
        body = _prose(
            "The annual fee is INR 4999 and is reversed on high yearly spend.", 90
        )
        text = f"# Card\n\n## Fees and charges\n{body}\n"
        chunks = chunker.chunk(text, {"document_type": "card_profile", "source_path": "f.md"})

        assert len(chunks) > 1, "long fact section should split into multiple chunks"
        for c in chunks:
            assert c.metadata["content_class"] == "fact"
            assert count_tokens(c.text) <= 350, count_tokens(c.text)

    def test_narrative_chunks_larger_but_bounded(self):
        """Narrative sections use a bigger target (400-600) than fact sizing."""
        chunker = SemanticChunker()
        body = _prose(
            "Routing genuine travel spend through eligible aggregators shifts it "
            "into the accelerated earn bucket without changing behaviour.", 90
        )
        text = f"# Guide\n\n## Optimization strategy\n{body}\n"
        chunks = chunker.chunk(text, {"document_type": "optimization", "source_path": "o.md"})

        assert len(chunks) > 1
        for c in chunks:
            assert c.metadata["content_class"] == "narrative"
            assert count_tokens(c.text) <= 600, count_tokens(c.text)
        # At least one narrative chunk exceeds the fact ceiling, proving the
        # per-content-type sizing actually differs.
        assert max(count_tokens(c.text) for c in chunks) > 350

    def test_same_body_sizes_differ_by_content_type(self):
        chunker = SemanticChunker()
        body = _prose("Points are earned on eligible retail spend every month.", 120)
        fact = chunker.chunk(
            f"## Rewards\n{body}\n", {"document_type": "card_profile", "source_path": "a.md"}
        )
        narrative = chunker.chunk(
            f"## Overview\n{body}\n", {"document_type": "optimization", "source_path": "b.md"}
        )
        # Larger target => fewer, bigger chunks for the identical body.
        assert len(narrative) < len(fact)

    def test_uses_real_tokenizer_not_characters(self):
        """Sizing is measured in tokens: a section far over the old 600-char
        threshold but well under the token target stays a single chunk."""
        chunker = SemanticChunker()
        # ~120 tokens but ~700 characters -> would have split under the old
        # 600-char rule; must stay one chunk under 300-token fact sizing.
        body = _prose("Reward points accrue on spend.", 24)
        assert len(body) > 600
        assert count_tokens(body) < 300
        chunks = chunker.chunk(
            f"## Rewards\n{body}\n", {"document_type": "card_profile", "source_path": "t.md"}
        )
        non_table = [c for c in chunks if not c.metadata.get("is_table_row")]
        assert len(non_table) == 1


# ==================== Change 3: table row-level chunking ==================

class TestTableRowChunking:
    def test_each_row_becomes_a_self_describing_chunk(self):
        chunker = SemanticChunker()
        text = (
            "## Base earn rates\n\n"
            "| Spend tier | Earn rate |\n"
            "|---|---|\n"
            "| INR0-50,000/month | 4 RP per INR100 |\n"
            "| Above INR50,000/month | 2 RP per INR100 |\n"
        )
        chunks = chunker.chunk(text, {"document_type": "card_profile", "source_path": "r.md"})
        rows = [c for c in chunks if c.metadata.get("is_table_row")]

        assert len(rows) == 2, "one chunk per data row"
        for c in rows:
            # Column headers preserved so the row is self-describing.
            assert "Spend tier:" in c.text
            assert "Earn rate:" in c.text
        joined = "\n".join(c.text for c in rows)
        assert "4 RP per INR100" in joined
        assert "2 RP per INR100" in joined
        # A specific rate row is retrievable independently of the other row.
        first = next(c for c in rows if "INR0-50,000/month" in c.text)
        assert "2 RP per INR100" not in first.text

    def test_prose_around_table_is_kept_separate(self):
        chunker = SemanticChunker()
        text = (
            "## Fees\n\n"
            "The joining fee applies once at issuance.\n\n"
            "| Fee type | Amount |\n"
            "|---|---|\n"
            "| Joining fee | INR4999 |\n"
        )
        chunks = chunker.chunk(text, {"document_type": "card_profile", "source_path": "p.md"})
        prose = [c for c in chunks if not c.metadata.get("is_table_row")]
        rows = [c for c in chunks if c.metadata.get("is_table_row")]
        assert any("joining fee applies" in c.text for c in prose)
        assert len(rows) == 1
        assert "Fee type:" in rows[0].text and "Joining fee" in rows[0].text


# ==================== Change 5: contextual prefix template ================

class TestContextPrefix:
    def test_full_metadata_renders_complete_sentence(self):
        meta = {
            "section_type": "fees",
            "card_name": "HSBC TravelOne Credit Card",
            "issuer": "HSBC India",
            "category": "travel",
            "fee_tier": "tier_3",
            "effective_date": "2026-07-19",
        }
        assert build_context_prefix(meta) == (
            "This is the fees section of the HSBC TravelOne Credit Card "
            "(HSBC India) credit card profile — travel category, Tier 3, "
            "as of 2026-07-19."
        )

    def test_missing_effective_date_drops_as_of_clause(self):
        meta = {
            "section_type": "rewards",
            "card_name": "HDFC Millennia",
            "issuer": "HDFC Bank",
            "category": "cashback_online_shopping",
            "fee_tier": "tier_1",
        }
        prefix = build_context_prefix(meta)
        assert "as of" not in prefix
        assert prefix.endswith("Tier 1.")

    def test_all_optional_fields_missing_still_valid(self):
        prefix = build_context_prefix({})
        assert prefix == "This is a section of a credit card profile."
        assert "—" not in prefix  # no dangling qualifier separator

    def test_sentinel_values_treated_as_missing(self):
        meta = {"section_type": "none", "card_name": "Unknown", "issuer": "", "category": "n/a"}
        assert build_context_prefix(meta) == "This is a section of a credit card profile."


# ==================== Change 4: heading prepended to embedded text ========

class TestContextualizeChunkText:
    def test_heading_and_prefix_prepended(self):
        meta = {
            "section": "Base earn rates",
            "section_type": "rewards",
            "card_name": "HSBC TravelOne Credit Card",
            "issuer": "HSBC India",
        }
        out = contextualize_chunk_text("4 RP per INR100", meta)
        lines = out.splitlines()
        assert lines[0].startswith("This is the rewards section")
        assert "## Base earn rates" in out
        assert out.strip().endswith("4 RP per INR100")

    def test_subsection_wins_over_section(self):
        meta = {"section": "Rewards", "subsection": "Base earn rates"}
        out = contextualize_chunk_text("body", meta)
        assert "## Base earn rates" in out
        assert "## Rewards" not in out

    def test_no_metadata_returns_text_unchanged(self):
        out = contextualize_chunk_text("just the body", {})
        # With no usable metadata the generic prefix still applies but no
        # heading line is added.
        assert "## " not in out
        assert out.strip().endswith("just the body")
