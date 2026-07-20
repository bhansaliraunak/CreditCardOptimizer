# Knowledge Base

Card content for the Credit Card Optimizer's RAG pipeline. The full rationale,
metadata schema and onboarding workflow live in
[`docs/KNOWLEDGE_BASE_DESIGN.md`](../docs/KNOWLEDGE_BASE_DESIGN.md).

## Layout

| Path | Contents |
|---|---|
| `cards/<category>/<card-slug>/profile.md` | Canonical, one-file-per-card profile. Category = physical folder; fee tier = front-matter metadata. |
| `cards/<category>/<card-slug>/*.md` | Optional card-specific supplements (e.g. `optimization.md`). |
| `reference/` | Shared, card-agnostic docs (issuers, transfer partners, lounge programs, fee/GST rules, forex, insurance). Linked, not copy-pasted. |
| `updates/<card-slug>/<YYYY-MM>-*.md` | Dated policy changes / devaluations. |
| `offers/<YYYY-MM>-*.md` | Time-limited merchant offers. |
| `_generated/` | Auto-built browse-by-category / browse-by-fee-tier indexes. Do not hand-edit. |

Categories are the 7 `CardCategory` values; all folders are pre-created so a new
card never triggers a restructure.

## Adding a card (short version)
1. Pick the `CardCategory` and `FeeTier` (use `classification.py` helpers if unsure).
2. Create `cards/<category>/<issuer-product>/profile.md` with the required
   front-matter (see the design doc §4.1).
3. Link shared facts from `reference/` instead of duplicating them.
4. Run `python scripts/validate_knowledge_base.py` — it fails on missing/invalid
   metadata or a misplaced file.
5. Rebuild indexes: `python scripts/validate_knowledge_base.py --write-index`,
   then ingest: `python src/refresh_knowledge_base.py --card <card_id>`.
