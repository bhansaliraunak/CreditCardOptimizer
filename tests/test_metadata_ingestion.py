"""
Tests for RAG Phase 1: full metadata tagging in the ingestion path.

Covers the five Phase-1 fixes:
  1. Per-chunk metadata tagging (section_type, dates, promoted numeric facts).
  2. Per-section (not per-document) collection routing.
  3. Conflict detection grouped by (card_id, section_type) instead of a null key.
  4. YAML front-matter parsing (values with colons not truncated).
  5. Content-hash change detection + delete-before-reinsert orphan cleanup.

Modules are loaded by file path (following tests/test_authority_ranking.py) so
the suite runs without importing the heavy ``credit_optimizer.ingestion``
package __init__ (which eagerly imports the sentence-transformers embedder).
For the retriever conflict-detection test, ``sentence_transformers`` is stubbed
in sys.modules so the vector-store import chain resolves without the optional
heavy dependency.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src" / "credit_optimizer"
KB = Path(__file__).resolve().parent.parent / "knowledge_base"


def _load(name: str, relpath: str):
    spec = importlib.util.spec_from_file_location(name, SRC / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


st = _load("_p1_section_tagger", "ingestion/section_tagger.py")


@pytest.fixture(scope="module")
def parse_chunk():
    parser = _load("_p1_parser", "ingestion/parser.py").DocumentParser()
    chunker = _load("_p1_chunker", "ingestion/chunker.py").SemanticChunker()

    def _run(relpath: str):
        text, metadata = parser.parse(KB / relpath)
        chunks = chunker.chunk(text, metadata)
        for c in chunks:
            st.enrich_chunk_metadata(c.metadata, metadata, c.text)
        return chunks, metadata

    return _run


# ==================== Fix 4: YAML front matter parsing ====================

class TestYamlFrontMatter:
    def test_source_url_with_colons_not_truncated(self):
        parser = _load("_p1_parser_yaml", "ingestion/parser.py").DocumentParser()
        content = (
            "---\n"
            "card_id: hdfc_millennia\n"
            "source: https://www.hdfcbank.com/x/y-mitc.pdf\n"
            "annual_fee_inr: 1000\n"
            "effective_date: 2024-01-01\n"
            "---\n\n"
            "# Body\n"
        )
        fm = parser._extract_frontmatter(content)
        # The naive splitter truncated at the first ':' -> "https".
        assert fm["source"] == "https://www.hdfcbank.com/x/y-mitc.pdf"
        # Scalars keep their YAML-native types.
        assert fm["annual_fee_inr"] == 1000

    def test_real_kb_profile_source_intact(self, parse_chunk):
        _chunks, metadata = parse_chunk(
            "cards/cashback-online-shopping/hdfc-millennia/profile.md"
        )
        assert str(metadata["source"]).startswith("https://")
        assert "mitc.pdf" in str(metadata["source"])

    def test_malformed_frontmatter_returns_empty(self):
        parser = _load("_p1_parser_bad", "ingestion/parser.py").DocumentParser()
        assert parser._extract_frontmatter("no front matter here") == {}


# ==================== Fix 1: section_type + numeric facts ====================

class TestSectionTypeInference:
    @pytest.mark.parametrize(
        "heading,expected",
        [
            ("Annual Fee", "fees"),
            ("Fuel Surcharge Waiver", "fees"),
            ("Earn Rates", "rewards"),
            ("Reward Currency", "rewards"),
            ("Quarterly Milestone", "milestone"),
            ("Annual Milestone Tiers", "milestone"),
            ("Reward Redemption Paths", "redemption"),
            ("Lounge Access", "lounge"),
            ("Eligibility", "eligibility"),
            ("Pros", "pros"),
            ("Cons", "cons"),
            ("Competitor Cards", "competitors"),
        ],
    )
    def test_headings_map_to_controlled_vocab(self, heading, expected):
        assert st.infer_section_type(heading) == expected
        assert expected in st.SECTION_TYPES

    def test_unknown_heading_left_unset(self):
        assert st.infer_section_type("Serviceable Cities") is None
        assert st.infer_section_type("") is None


class TestNumericFactPromotion:
    def test_fee_parsing(self):
        assert st.parse_annual_fee_inr("Annual Fee\n₹1,000 + 18% GST") == 1000
        assert st.parse_joining_fee_inr("Joining Fee\n₹500 (one-time)") == 500

    def test_forex_markup(self):
        assert st.parse_forex_markup_pct("Foreign currency markup: 3.5% + GST") == 3.5

    def test_milestone_threshold_with_grouping(self):
        assert (
            st.parse_milestone_spend_threshold_inr(
                "Spend ₹30,000 in a calendar quarter"
            )
            == 30000
        )

    def test_milestone_threshold_lakh_unit(self):
        assert (
            st.parse_milestone_spend_threshold_inr("Spend INR8 lakh in a year")
            == 800000
        )

    def test_lounge_visits_domestic(self):
        assert st.parse_lounge_visits_domestic("8 domestic lounge visits/year") == 8

    def test_unparseable_returns_none(self):
        assert st.parse_annual_fee_inr("no fee mentioned here") is None
        assert st.parse_forex_markup_pct("no markup") is None
        assert st.parse_milestone_spend_threshold_inr("no threshold") is None

    def test_enrich_populates_real_values_end_to_end(self, parse_chunk):
        chunks, _meta = parse_chunk(
            "cards/cashback-online-shopping/hdfc-millennia/profile.md"
        )
        # Every chunk gets real dates (no silent default-at-retrieval).
        assert all(c.metadata.get("effective_date") == "2024-01-01" for c in chunks)
        assert all(c.metadata.get("last_verified") for c in chunks)
        # At least one chunk carries each promoted fact.
        assert any(c.metadata.get("section_type") == "milestone" for c in chunks)
        assert any(
            c.metadata.get("milestone_spend_threshold_inr") == 30000 for c in chunks
        )
        assert any(c.metadata.get("forex_markup_pct") == 3.5 for c in chunks)
        assert all(c.metadata.get("annual_fee_inr") == 1000 for c in chunks)

    def test_offer_gets_expiry_date(self, parse_chunk):
        chunks, _meta = parse_chunk("offers/2025-05-swiggy-hdfc-offer.md")
        assert chunks
        assert all(c.metadata.get("expiry_date") == "2025-05-31" for c in chunks)
        assert all(c.metadata.get("effective_date") == "2025-05-01" for c in chunks)

    def test_non_offer_expiry_is_none_sentinel(self, parse_chunk):
        chunks, _meta = parse_chunk(
            "cards/cashback-online-shopping/hdfc-millennia/profile.md"
        )
        assert all(c.metadata.get("expiry_date") == "none" for c in chunks)


# ==================== Fix 2: per-section collection routing ====================

class TestPerSectionRouting:
    def test_milestone_section_in_profile_routes_to_milestones(self):
        chunk_meta = {"section_type": "milestone"}
        doc_meta = {"document_type": "card_profile"}
        assert st.resolve_collection(chunk_meta, doc_meta) == "card_milestones"

    def test_redemption_section_in_profile_routes_to_redemption(self):
        chunk_meta = {"section_type": "redemption"}
        doc_meta = {"document_type": "card_profile"}
        assert st.resolve_collection(chunk_meta, doc_meta) == "redemption_paths"

    def test_plain_section_routes_to_card_facts(self):
        assert (
            st.resolve_collection(
                {"section_type": "fees"}, {"document_type": "card_profile"}
            )
            == "card_facts"
        )

    def test_document_level_offer_overrides_section(self):
        # An offer doc routes uniformly regardless of section_type.
        assert (
            st.resolve_collection(
                {"section_type": "milestone"}, {"document_type": "limited_offer"}
            )
            == "merchant_offers"
        )

    def test_policy_update_routes_to_updates(self):
        assert (
            st.resolve_collection({}, {"document_type": "policy_update"})
            == "card_updates"
        )

    def test_real_profile_reaches_milestone_and_redemption_collections(
        self, parse_chunk
    ):
        chunks, meta = parse_chunk("cards/travel/amex-platinum-travel/profile.md")
        collections = {st.resolve_collection(c.metadata, meta) for c in chunks}
        # These two collections were previously unreachable (routing was on the
        # document-level card_profile type).
        assert "card_milestones" in collections
        assert "redemption_paths" in collections


# ==================== Fix 3: conflict detection grouping ====================

def _load_retriever():
    """Import the retriever with sentence_transformers stubbed out."""
    if "sentence_transformers" not in sys.modules:
        fake = types.ModuleType("sentence_transformers")
        fake.SentenceTransformer = object
        sys.modules["sentence_transformers"] = fake
    from credit_optimizer.retrieval.retriever import RetrievalEngine
    from credit_optimizer.retrieval.models import RetrievedChunk
    from credit_optimizer.vector_store import CollectionName
    return RetrievalEngine, RetrievedChunk, CollectionName


def _make_chunk(RetrievedChunk, CollectionName, *, chunk_id, section_type,
                authority_tier, effective_date):
    return RetrievedChunk(
        chunk_id=chunk_id,
        collection=CollectionName.CARD_FACTS,
        content="x",
        card_id="hdfc_millennia",
        card_name="HDFC Millennia",
        issuer="HDFC",
        source_url="https://x",
        authority_tier=authority_tier,
        topic_primary="unknown",  # the null-ish value the old grouping saw
        section_type=section_type,
        effective_date=effective_date,
        last_verified=effective_date,
        metadata={"section_type": section_type},
        semantic_similarity=0.9,
        authority_score=0.5,
        recency_score=0.5,
        composite_score=0.7,
    )


class TestConflictDetectionGrouping:
    def test_distinct_sections_are_not_treated_as_conflicts(self):
        RetrievalEngine, RetrievedChunk, CollectionName = _load_retriever()
        engine = RetrievalEngine.__new__(RetrievalEngine)
        chunks = [
            _make_chunk(RetrievedChunk, CollectionName, chunk_id="a",
                        section_type="fees", authority_tier=1,
                        effective_date="2024-01-01"),
            _make_chunk(RetrievedChunk, CollectionName, chunk_id="b",
                        section_type="rewards", authority_tier=3,
                        effective_date="2025-04-01"),
        ]
        primary, context, conflicts = engine._conflict_detection(chunks)
        # Different section_types must NOT collapse into one group -> no conflict,
        # and neither chunk gets demoted to context.
        assert conflicts == []
        assert len(primary) == 2
        assert context == []

    def test_same_section_different_authority_is_a_conflict(self):
        RetrievalEngine, RetrievedChunk, CollectionName = _load_retriever()
        engine = RetrievalEngine.__new__(RetrievalEngine)
        chunks = [
            _make_chunk(RetrievedChunk, CollectionName, chunk_id="official",
                        section_type="fees", authority_tier=1,
                        effective_date="2024-01-01"),
            _make_chunk(RetrievedChunk, CollectionName, chunk_id="blog",
                        section_type="fees", authority_tier=5,
                        effective_date="2025-01-01"),
        ]
        primary, context, conflicts = engine._conflict_detection(chunks)
        assert len(conflicts) == 1
        assert len(primary) == 1
        assert primary[0].chunk_id == "official"  # higher authority kept
        assert context[0].chunk_id == "blog"
        assert conflicts[0].topic == "fees"

    def test_grouping_key_uses_section_type_not_topic_primary(self):
        RetrievalEngine, RetrievedChunk, CollectionName = _load_retriever()
        engine = RetrievalEngine.__new__(RetrievalEngine)
        # Both chunks share the null topic_primary="unknown" (the old key), but
        # have different section_types. If grouping still used topic_primary
        # they'd be a spurious conflict; with section_type they are independent.
        chunks = [
            _make_chunk(RetrievedChunk, CollectionName, chunk_id="m",
                        section_type="milestone", authority_tier=1,
                        effective_date="2024-01-01"),
            _make_chunk(RetrievedChunk, CollectionName, chunk_id="r",
                        section_type="rewards", authority_tier=6,
                        effective_date="2025-01-01"),
        ]
        _primary, _context, conflicts = engine._conflict_detection(chunks)
        assert conflicts == []


# ==================== Fix 5: content-hash / orphan cleanup ====================

class TestOrphanCleanupHelpers:
    """
    Unit-level coverage of the change-detection + delete-before-reinsert wiring
    using a fake store (the real ChromaDB VectorStore needs the embedder stack).
    """

    def _pipeline_with_fake_store(self):
        # Load the pipeline module in isolation, stubbing its heavy collaborators.
        content_hasher = _load("_p1_hasher", "ingestion/content_hasher.py")

        class FakeStore:
            def __init__(self):
                # source_key -> (content_hash, chunk_ids)
                self.sources = {}
                self.deleted = []

            def get_source_content_hash(self, where):
                key = tuple(sorted(where.items()))
                entry = self.sources.get(key)
                return entry[0] if entry else None

            def delete_by_source(self, where):
                key = tuple(sorted(where.items()))
                entry = self.sources.pop(key, None)
                n = len(entry[1]) if entry else 0
                self.deleted.append((where, n))
                return n

            def upsert(self, collection, ids, embeddings, texts, metadatas):
                key = (("source_path", metadatas[0]["source_path"]),)
                prev = self.sources.get(key)
                existing = list(prev[1]) if prev else []
                existing_ids = existing + [i for i in ids if i not in existing]
                self.sources[key] = (metadatas[0]["content_hash"], existing_ids)

        return content_hasher, FakeStore

    def test_delete_by_source_removes_all_matching(self):
        _hasher, FakeStore = self._pipeline_with_fake_store()
        store = FakeStore()
        where = {"source_path": "p.md"}
        store.upsert("card_facts", ["p.md::0", "p.md::1"], [[0.0]] * 2,
                     ["a", "b"], [{"source_path": "p.md", "content_hash": "h1"}] * 2)
        assert store.get_source_content_hash(where) == "h1"
        removed = store.delete_by_source(where)
        assert removed == 2
        assert store.get_source_content_hash(where) is None

    def test_content_hash_detects_change(self):
        hasher = _load("_p1_hasher2", "ingestion/content_hasher.py").ContentHasher()
        h1 = hasher.hash_content("# Doc\nsection A\nsection B\n")
        h2 = hasher.hash_content("# Doc\nsection A\n")  # section B removed
        assert h1 != h2
        # Identical content -> identical hash (change detection skips re-ingest).
        assert hasher.hash_content("same") == hasher.hash_content("same")


def _build_pipeline_with_fakes():
    """
    Construct a real IngestionPipeline wired to in-memory fakes.

    sentence_transformers is stubbed so the module imports; the object is built
    via __new__ so the heavy Embedder/VectorStore __init__ never runs. This
    exercises the real _ingest_text orchestration (change detection, delete-
    before-reinsert, per-section routing).
    """
    if "sentence_transformers" not in sys.modules:
        fake = types.ModuleType("sentence_transformers")
        fake.SentenceTransformer = object
        sys.modules["sentence_transformers"] = fake
    from credit_optimizer.ingestion.ingestion_pipeline import IngestionPipeline
    from credit_optimizer.ingestion.chunker import SemanticChunker
    from credit_optimizer.ingestion.content_hasher import ContentHasher

    class FakeStore:
        def __init__(self):
            # collection -> {id: metadata}
            self.data = {}

        def get_source_content_hash(self, where):
            for coll in self.data.values():
                for meta in coll.values():
                    if all(meta.get(k) == v for k, v in where.items()):
                        return meta.get("content_hash")
            return None

        def delete_by_source(self, where):
            n = 0
            for coll in self.data.values():
                to_del = [
                    cid for cid, meta in coll.items()
                    if all(meta.get(k) == v for k, v in where.items())
                ]
                for cid in to_del:
                    del coll[cid]
                    n += 1
            return n

        def upsert(self, collection, ids, embeddings, texts, metadatas):
            coll = self.data.setdefault(collection, {})
            for cid, meta in zip(ids, metadatas):
                coll[cid] = meta

        def all_ids(self):
            return {cid for coll in self.data.values() for cid in coll}

    class FakeEmbedder:
        def embed_batch(self, texts):
            return [[0.0, 0.0, 0.0] for _ in texts]

    pipe = IngestionPipeline.__new__(IngestionPipeline)
    pipe._chunker = SemanticChunker()
    pipe._hasher = ContentHasher()
    pipe._embedder = FakeEmbedder()
    pipe._store = FakeStore()
    return pipe


class TestPipelineOrphanCleanupIntegration:
    def test_reingest_unchanged_is_skipped(self):
        pipe = _build_pipeline_with_fakes()
        text = (
            "# T\n\n## Earn Rates\n"
            "Earn 5 CashPoints per 150 rupees spent on online merchants such as "
            "Amazon and Flipkart, capped at a monthly ceiling.\n"
        )
        meta = {"source_path": "p.md", "document_type": "card_profile",
                "card_id": "c", "effective_date": "2024-01-01"}
        first = pipe._ingest_text(text, dict(meta))
        assert first > 0
        # Same content -> change detection returns 0 (no re-ingest).
        again = pipe._ingest_text(text, dict(meta))
        assert again == 0

    def test_shrinking_document_leaves_no_orphans(self):
        pipe = _build_pipeline_with_fakes()
        meta = {"source_path": "p.md", "document_type": "card_profile",
                "card_id": "c", "effective_date": "2024-01-01"}
        big = (
            "# T\n\n## Earn Rates\n"
            "Earn 5 CashPoints per 150 rupees spent everywhere including online.\n\n"
            "## Quarterly Milestone\n"
            "Spend 30,000 rupees in a calendar quarter to receive a voucher reward.\n\n"
            "## Lounge Access\n"
            "Eight complimentary domestic lounge visits per year are included here.\n"
        )
        pipe._ingest_text(big, dict(meta))
        big_ids = pipe._store.all_ids()
        assert len(big_ids) >= 3

        # Re-ingest a shrunk version: only one section remains.
        small = (
            "# T\n\n## Earn Rates\n"
            "Earn 5 CashPoints per 150 rupees spent everywhere including online.\n"
        )
        pipe._ingest_text(small, dict(meta))
        small_ids = pipe._store.all_ids()
        # Stale chunks from the removed sections were deleted before reinsert,
        # so the store shrank instead of accumulating orphans.
        assert small_ids
        assert len(small_ids) < len(big_ids)

    def test_milestone_section_routed_to_its_collection(self):
        pipe = _build_pipeline_with_fakes()
        meta = {"source_path": "p.md", "document_type": "card_profile",
                "card_id": "c", "effective_date": "2024-01-01"}
        text = (
            "# T\n\n## Earn Rates\n"
            "Earn 5 CashPoints per 150 rupees spent everywhere including online.\n\n"
            "## Quarterly Milestone\n"
            "Spend 30,000 rupees in a calendar quarter to receive a voucher reward.\n"
        )
        pipe._ingest_text(text, dict(meta))
        assert "card_milestones" in pipe._store.data
        assert pipe._store.data["card_milestones"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
