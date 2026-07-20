"""
Tests for authority-tier assignment during ingestion.

Regression coverage for the "flat Tier 6" bug: the lightweight ingestion path
(DocumentParser -> SemanticChunker) never attached an ``authority_tier`` to
chunk metadata, so the retriever's ``metadata.get("authority_tier", 6)`` fallback
tagged every chunk Tier 6 and authority-aware ranking became a no-op.

The parser/chunker modules are loaded by file path to avoid importing the
``credit_optimizer.ingestion`` package, whose ``__init__`` eagerly imports the
sentence-transformers embedder (heavy, optional dependency).
"""

import importlib.util
from pathlib import Path

import pytest

from credit_optimizer.registry.authority_tiers import (
    AuthorityTier,
    infer_authority_tier,
)

SRC = Path(__file__).resolve().parent.parent / "src" / "credit_optimizer"
KB = Path(__file__).resolve().parent.parent / "knowledge_base"


def _load(name: str, relpath: str):
    spec = importlib.util.spec_from_file_location(name, SRC / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _enrich(metadata: dict) -> None:
    """Mirror IngestionPipeline._enrich_authority for the isolated modules."""
    if metadata.get("authority_tier") is not None:
        return
    metadata["authority_tier"] = infer_authority_tier(
        document_type=str(metadata.get("document_type", "")),
        source=str(metadata.get("source", metadata.get("source_url", ""))),
        reference_type=str(metadata.get("reference_type", "")),
    )


# ==================== infer_authority_tier unit tests ====================

class TestInferAuthorityTier:
    def test_mitc_pdf_is_highest(self):
        tier = infer_authority_tier(
            "card_profile",
            source="https://www.hdfcbank.com/.../millennia-card-mitc.pdf",
        )
        assert tier == AuthorityTier.MITC_PDF == 1

    def test_official_product_page(self):
        tier = infer_authority_tier(
            "card_profile",
            source="https://www.hsbc.co.in/credit-cards/products/travelone/",
        )
        assert tier == AuthorityTier.OFFICIAL_PRODUCT_PAGE == 3

    def test_policy_update_is_press_release_tier(self):
        assert infer_authority_tier("policy_update") == AuthorityTier.PRESS_RELEASE == 4

    def test_reference_is_journalism_tier(self):
        assert (
            infer_authority_tier("reference", reference_type="forex")
            == AuthorityTier.ESTABLISHED_JOURNALISM
            == 5
        )

    def test_optimization_is_community_tier(self):
        assert infer_authority_tier("optimization") == AuthorityTier.COMMUNITY == 6

    def test_limited_offer_is_product_page_tier(self):
        assert infer_authority_tier("limited_offer") == 3

    def test_unknown_defaults_to_lowest(self):
        assert infer_authority_tier("something_else") == 6
        assert infer_authority_tier("") == 6

    def test_different_document_types_get_different_tiers(self):
        """The core regression assertion: distinct content types -> distinct tiers."""
        tiers = {
            infer_authority_tier(
                "card_profile", source="x/millennia-card-mitc.pdf"
            ),
            infer_authority_tier(
                "card_profile", source="https://issuer.com/product"
            ),
            infer_authority_tier("policy_update"),
            infer_authority_tier("reference"),
            infer_authority_tier("optimization"),
        }
        # Not all collapsed to a single tier (the bug produced {6}).
        assert len(tiers) >= 4
        assert tiers != {6}


# ============ end-to-end: real KB docs through parse -> enrich -> chunk ============

@pytest.fixture(scope="module")
def modules():
    parser_mod = _load("_it_parser", "ingestion/parser.py")
    chunker_mod = _load("_it_chunker", "ingestion/chunker.py")
    return parser_mod.DocumentParser(), chunker_mod.SemanticChunker()


def _chunk_file(modules, relpath: str):
    parser, chunker = modules
    text, metadata = parser.parse(KB / relpath)
    _enrich(metadata)
    return chunker.chunk(text, metadata)


class TestIngestionAttachesAuthorityTier:
    def test_every_chunk_gets_a_tier(self, modules):
        chunks = _chunk_file(
            modules, "cards/travel/hsbc-travelone/profile.md"
        )
        assert chunks, "expected chunks from the HSBC profile"
        assert all("authority_tier" in c.metadata for c in chunks)

    def test_profile_and_update_get_different_tiers(self, modules):
        """A card_facts profile must not share the same tier as a card_updates doc."""
        profile_chunks = _chunk_file(
            modules, "cards/travel/hsbc-travelone/profile.md"
        )
        update_chunks = _chunk_file(
            modules, "updates/hdfc-millennia/2025-04-devaluation-notice.md"
        )
        profile_tiers = {c.metadata["authority_tier"] for c in profile_chunks}
        update_tiers = {c.metadata["authority_tier"] for c in update_chunks}

        # Each document is internally consistent...
        assert profile_tiers == {AuthorityTier.OFFICIAL_PRODUCT_PAGE}
        assert update_tiers == {AuthorityTier.PRESS_RELEASE}
        # ...and the two document types are differentiated (the bug made them equal).
        assert profile_tiers != update_tiers

    def test_no_chunk_is_flat_tier_6(self, modules):
        """Regression: the trace showed every chunk at Tier 6 across doc types."""
        all_tiers = set()
        for rel in (
            "cards/travel/hsbc-travelone/profile.md",
            "cards/travel/amex-platinum-travel/profile.md",
            "cards/cashback-online-shopping/hdfc-millennia/profile.md",
            "updates/hdfc-millennia/2025-04-devaluation-notice.md",
        ):
            for c in _chunk_file(modules, rel):
                all_tiers.add(c.metadata["authority_tier"])

        assert all_tiers != {6}, "all chunks collapsed to Tier 6 (bug not fixed)"
        # hdfc-millennia profile is sourced from an MITC PDF -> Tier 1 present.
        assert AuthorityTier.MITC_PDF in all_tiers


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
