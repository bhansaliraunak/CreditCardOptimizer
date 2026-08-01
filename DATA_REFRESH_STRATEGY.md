# Data Refresh Strategy & Pipeline Guide

## Overview

This document explains how to maintain data freshness and keep the vector store in sync with the knowledge base.

All commands are run from the **project root** (`CreditCardOptimizer/`). Paths are resolved absolutely via `src/credit_optimizer/config.py`, anchored to the repo root — the shell's working directory does not matter.

> **Post-redesign note (July 2026):** The ingestion pipeline was significantly redesigned. Key changes that affect how you author and ingest documents are called out with a `▲ Changed` marker throughout this guide.

---

## Quick Reference

### First-time setup / after the redesign — full wipe and re-index
```bash
PYTHONPATH=src conda run -n creditcard python src/clear_and_refresh.py
```
This is required once after the redesign because all existing Chroma embeddings were generated without section-heading prefixes and carry no `section_type` or `content_hash` metadata. They are structurally incompatible with the new pipeline.

### Add or update a card / ingest an update notice
```bash
PYTHONPATH=src conda run -n creditcard python src/refresh_knowledge_base.py --full
```

### Ingest a single file (devaluation notice, new offer)
```bash
PYTHONPATH=src conda run -n creditcard python src/refresh_knowledge_base.py \
  --file knowledge_base/updates/hdfc-millennia/2025-04-devaluation-notice.md
```

### Update a single card (profile + all its updates)
```bash
PYTHONPATH=src conda run -n creditcard python src/refresh_knowledge_base.py --card hdfc_millennia
```

### Remove a card (full wipe + re-ingest)
```bash
PYTHONPATH=src conda run -n creditcard python src/clear_and_refresh.py
```

### Check vector store status
```bash
PYTHONPATH=src conda run -n creditcard python src/refresh_knowledge_base.py --stats
```
After the first post-redesign re-index, `card_milestones` and `redemption_paths` should show non-zero chunk counts for the first time. If they remain at zero, milestone or redemption sections are not present in any ingested profile.

### List available cards
```bash
PYTHONPATH=src conda run -n creditcard python src/refresh_knowledge_base.py --list
```

### Run the CLI
```bash
cd src && conda run -n creditcard python -m credit_optimizer.cli
```

---

## System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                      Knowledge Base (Source)                     │
│   knowledge_base/cards/<category>/<slug>/profile.md              │
│   knowledge_base/cards/<category>/<slug>/optimization.md         │
│   knowledge_base/updates/<slug>/<date>-*.md                      │
│   knowledge_base/offers/<date>-*.md                              │
│   knowledge_base/reference/issuers|lounge-programs|...           │
│   knowledge_base/strategies/   (analyst-written guidance)        │
└──────────────────────┬───────────────────────────────────────────┘
                       │  DocumentParser → SemanticChunker → Embedder
                       ↓
┌──────────────────────────────────────────────────────────────────┐
│                    Vector Store (ChromaDB)                        │
│   5 collections — routed per section, not per document:          │
│     card_facts        core facts, fees, earn rates, eligibility  │
│     card_updates      policy changes, devaluations (dated)       │
│     card_milestones   milestone/spend-target sections            │
│     redemption_paths  transfer partners, award charts            │
│     merchant_offers   time-limited offers (expiry-filtered)      │
│   Persisted at: <repo_root>/chroma_store/                        │
└──────────────────────┬───────────────────────────────────────────┘
                       │  RetrievalEngine (query-type routing)
                       ↓
┌──────────────────────────────────────────────────────────────────┐
│                   Registry Store (SQLite)                         │
│       Card manifests, source records, freshness dates            │
│          Persisted at: <repo_root>/registry.db                   │
└──────────────────────────────────────────────────────────────────┘
```

All paths (`chroma_store`, `knowledge_base`, `conversations.db`) resolve relative to the repo root via `src/credit_optimizer/config.py`.

---

## Pipeline 1: Ingestion Pipeline (always required)

**Trigger when:**
- A new card profile is added to `knowledge_base/cards/`
- An existing card's `profile.md` is edited
- A devaluation notice or policy change is published (add to `knowledge_base/updates/<slug>/`)
- A new time-limited offer is added (add to `knowledge_base/offers/`)
- Any `reference/` document is updated

### Full refresh (recommended for most cases)
```bash
PYTHONPATH=src conda run -n creditcard python src/refresh_knowledge_base.py --full
```

### Single card update (profile + all its update notices)
```bash
PYTHONPATH=src conda run -n creditcard python src/refresh_knowledge_base.py --card hdfc_millennia
```

### Single file update (fastest for one new notice or offer)
```bash
PYTHONPATH=src conda run -n creditcard python src/refresh_knowledge_base.py \
  --file knowledge_base/updates/hdfc-millennia/2025-04-devaluation-notice.md
```

**▲ Changed — what the pipeline now does:**

1. Parses markdown with `yaml.safe_load` for front matter (previously a hand-rolled parser that silently truncated URLs and multi-value fields).
2. Chunks content by `##`/`###` headers; sub-splits long sections.
3. **Prepends the section heading to every chunk's embedded text** so `"4 RP per ₹100"` is embedded as `"Base earn rates — 4 RP per ₹100"`. This was missing before and caused decontextualised embeddings.
4. Tags each chunk with the full metadata schema (see §Metadata Standards below).
5. Routes each chunk to the correct collection **by `section_type`** (not by `document_type`). Milestone sections inside `profile.md` now correctly reach `card_milestones`; redemption sections reach `redemption_paths`.
6. **Content-hash change detection:** queries existing chunks for this source file, deletes orphaned chunks (sections that no longer exist), skips unchanged chunks, and only re-embeds chunks whose text has changed.
7. Computes cosine similarity as `1 - (distance / 2.0)` — the previous `1 - distance` formula produced negative similarities for any distance > 1.

---

## Pipeline 2: Registry Update (recommended after new cards)

Run after ingesting a brand-new card to register its metadata in SQLite:

```python
from credit_optimizer.registry import RegistryStore
from credit_optimizer.registry.models import CardManifest
from datetime import datetime

registry = RegistryStore()

manifest = CardManifest(
    card_id="hsbc_travelone",
    card_name="HSBC TravelOne Credit Card",
    issuer="HSBC India",
    card_family="TravelOne",
    card_network="visa",
    reward_currency_type="issuer_points",
    completeness_score=0.90,
    covered_dimensions=["rewards", "fees", "milestone", "lounge", "eligibility"],
    missing_dimensions=[],
    overall_freshness_date=datetime(2026, 7, 19),
    active=True,
    created_at=datetime.utcnow()
)

registry.register_card(manifest)
```

**What it does:**
- Tracks card metadata and freshness dates in SQLite
- Controls which cards appear in recommendations (`active=True/False`)

---

## Pipeline 3: Fact Extraction (automatic at query time)

No manual trigger needed. This runs automatically during every query:

1. `RetrievalEngine` classifies the query type (comparison / eligibility / feature-specific / general recommendation) using deterministic heuristics.
2. Comparison queries are decomposed into independent per-card sub-queries to prevent cross-card attribution errors.
3. Retrieval runs across the relevant collections with metadata pre-filtering.
4. **Update-supersedes-fact resolution:** when a `card_update` chunk and a `card_fact` chunk address the same `(card_id, section_type)`, the `card_update` always wins if its `effective_date` is more recent — regardless of authority tier. The LLM still receives the superseded fact as context, marked `is_superseded=True`.
5. LLM extracts structured facts; the optimization engine computes utility scores; the ranker orders cards and the explanation generator produces the response.

---

## Handling Updates & Devaluations

### Where to place update files

**▲ Changed — folder layout:** Update notices now live under `knowledge_base/updates/<card-slug>/`, not inside the card's own folder. The `--card` command automatically searches both `cards/` and `updates/` directories.

```
knowledge_base/
├── cards/
│   └── cashback-online-shopping/
│       └── hdfc-millennia/
│           └── profile.md          ← base facts (effective_date: 2024-01-01)
└── updates/
    └── hdfc-millennia/
        └── 2025-04-devaluation-notice.md   ← policy update (effective_date: 2025-04-01)
```

### Adding a devaluation notice

1. Create a new file under `knowledge_base/updates/<card-slug>/`:
   ```
   knowledge_base/updates/hdfc-millennia/2025-04-devaluation-notice.md
   ```

2. Use `policy_update` as `document_type` and set `effective_date` accurately — **this date is what determines precedence**, not the file name or authority tier:

   ```markdown
   ---
   card_id: hdfc_millennia
   document_type: policy_update
   update_type: devaluation
   effective_date: 2025-04-01
   severity: high
   source_url: https://www.hdfcbank.com/millennia-reward-update-2025
   authority_tier: 2
   ---

   ## Earn Rates
   HDFC Bank has revised CashPoint earn rates effective April 1 2025.
   Online merchant rate reduced from 5 CashPoints per ₹150 to 3 CashPoints per ₹150.
   Dining, grocery and entertainment categories remain at 5 CashPoints per ₹150.
   ```

3. Ingest it:
   ```bash
   PYTHONPATH=src conda run -n creditcard python src/refresh_knowledge_base.py \
     --file knowledge_base/updates/hdfc-millennia/2025-04-devaluation-notice.md
   ```

4. **▲ Changed — what happens now:**
   - The update chunk is stored in `card_updates` with `content_layer=card_update`.
   - At query time, `resolve_conflicts()` groups the update and the base-profile chunk under `(hdfc_millennia, rewards)`.
   - The update chunk wins because `effective_date 2025-04-01 > 2024-01-01`, regardless of authority tier.
   - The base-profile chunk is moved to context with `is_superseded=True` so the LLM knows to prefer the update.
   - Previously, the authority-tier logic was inverting this, demoting fresh devaluation notices in favour of older but "higher-authority" base facts.

---

## Metadata Standards

### ▲ Changed — full front matter schema

Every `profile.md` must validate against this schema. Fields marked `required` will cause a metadata warning if missing; fields marked `recommended` unlock numeric filtering in queries.

```yaml
---
# Identity (required)
card_id: hdfc-millennia              # slug format, kebab-case
card_name: HDFC Bank Millennia Credit Card
issuer: HDFC Bank
category: cashback_online_shopping   # travel|shopping|fuel|dining|entertainment|utility|premium
fee_tier: tier_1                     # tier_0 through tier_5

# Document provenance (required)
document_type: card_profile          # card_profile|policy_update|limited_offer|base_policy
authority_tier: 1                    # 0=regulatory, 1=MITC/official, 2=verified, 3=community, …6
effective_date: "2024-01-01"         # ISO date — determines update precedence
last_verified: "2026-07-19"          # ISO date — drives freshness scoring
source_url: https://www.hdfcbank.com/millennia-card-mitc.pdf

# Promoted numeric fields (recommended — enable $gte/$lte filter queries)
annual_fee_inr: 1000                 # integer, pre-GST
joining_fee_inr: 1000                # integer, pre-GST
forex_markup_pct: 3.5                # float, percentage
income_threshold_inr: 300000         # integer, minimum annual income for eligibility
lounge_visits_domestic: 0            # integer, annualised
lounge_visits_intl: 0                # integer, annualised
milestone_spend_threshold_inr: 30000 # integer, per-period threshold (note the period)
---
```

**Why numeric fields matter:** without `income_threshold_inr` in the front matter, an eligibility query like "cards I can get with ₹6L income" cannot use structured filtering and falls back to fuzzy similarity — which is unreliable for financial thresholds.

### Front matter for update notices

```yaml
---
card_id: hdfc_millennia              # must match the profile's card_id exactly
document_type: policy_update
update_type: devaluation             # devaluation|enhancement|fee_change|new_benefit|program_change
effective_date: "2025-04-01"         # the date the change takes effect — determines supersession
severity: high                       # high|medium|low
source_url: https://...
authority_tier: 2
---
```

### Front matter for time-limited offers

```yaml
---
card_id: hdfc_millennia
document_type: limited_offer
effective_date: "2025-06-01"
expiry_date: "2025-06-30"            # required for offers; chunks past this date are filtered out
source_url: https://...
authority_tier: 3
---
```

---

## Knowledge Base Structure

```
knowledge_base/
├── cards/
│   ├── cashback-online-shopping/
│   │   └── hdfc-millennia/
│   │       ├── profile.md           # canonical facts
│   │       └── optimization.md      # optional analyst guidance
│   ├── travel/
│   │   ├── hsbc-travelone/
│   │   │   ├── profile.md
│   │   │   └── optimization.md
│   │   └── amex-platinum-travel/
│   │       └── profile.md
│   ├── rewards-general-spending/    # (currently empty — add cards here)
│   ├── lifestyle-dining-entertainment/
│   ├── fuel/
│   ├── co-branded/
│   └── business-corporate-sme/
│
├── updates/
│   └── hdfc-millennia/
│       └── 2025-04-devaluation-notice.md
│
├── offers/
│   └── (time-limited offer files go here)
│
├── reference/                       # shared — never copy into card files
│   ├── issuers/
│   │   ├── hdfc-bank.md
│   │   ├── hsbc-india.md
│   │   └── american-express-india.md
│   ├── lounge-programs/
│   │   └── priority-pass.md
│   ├── transfer-partners/
│   │   └── hsbc-travelone-transfer-partners.md
│   ├── fee-gst-rules/
│   └── forex-markup/
│
└── strategies/                      # analyst-written optimization guidance
    ├── card-pairing-guides/
    ├── transfer-sweet-spots/
    ├── quarterly-category-rotations/
    └── devaluation-impact-reports/
```

**Key rules:**
- One `profile.md` per card slug — the canonical source of facts.
- Update notices go under `updates/<slug>/`, never inside the card folder itself.
- Shared facts (Priority Pass terms, issuer policies, transfer partner lists) go in `reference/` and are linked from `profile.md` via a `## Shared References` section. Never copy-paste shared content into individual card files.
- `strategies/` holds analyst-written pairing and optimization guides. These are tagged `content_layer=strategy` and retrieved for general recommendation queries.

---

## Section Headings and Collection Routing

**▲ Changed — how sections map to collections:**

The chunker infers a `section_type` from each `##`/`###` heading and uses it to route the chunk to the correct Chroma collection. This is what makes `card_milestones` and `redemption_paths` reachable for the first time — they previously received zero chunks because routing was per-document, not per-section.

| Heading keywords | `section_type` | Collection |
|---|---|---|
| fees, charge, annual fee, tariff | `fees` | `card_facts` |
| reward, earn, cashback, accelerat | `rewards` | `card_facts` |
| lounge, priority pass | `lounge` | `card_facts` |
| travel benefit, travel perk | `travel` | `card_facts` |
| milestone, threshold, anniversary | `milestone` | **`card_milestones`** |
| eligib, qualify, income, criteria | `eligibility` | `card_facts` |
| insurance, protection, cover | `insurance` | `card_facts` |
| redemption, transfer partner, award chart | `rewards` (redemption) | **`redemption_paths`** |
| pros | `pros` | `card_facts` |
| cons | `cons` | `card_facts` |
| competitor, comparison | `competitors` | `card_facts` |
| mitc, most important terms | `mitc` | `card_facts` |

**Use consistent section headings.** The keyword match is case-insensitive substring. A heading like `## Annual Milestone Bonus` will correctly route to `card_milestones`; `## Spend Targets` will not (add "milestone" or "threshold" to the heading).

---

## Environment Setup

Ensure your `.env` file at the project root contains:

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=4skl/gemma4-e4b-mtp:latest    # must match a model pulled in Ollama
OLLAMA_BASE_URL=http://localhost:11434
```

To use Anthropic instead:
```env
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
LLM_MODEL=claude-sonnet-4-20250514
```

Verify Ollama is running and the model is available:
```bash
curl http://localhost:11434/api/tags
```

---

## Complete Refresh Workflow

```bash
# Step 1: Add or update markdown files in knowledge_base/
vim knowledge_base/cards/travel/hsbc-travelone/profile.md

# Step 2: Full refresh (content-hash detection skips unchanged chunks)
PYTHONPATH=src conda run -n creditcard python src/refresh_knowledge_base.py --full

# Step 3: Verify ingestion — check all 5 collections have chunks
PYTHONPATH=src conda run -n creditcard python src/refresh_knowledge_base.py --stats

# Step 4: Run the CLI and test
cd src && conda run -n creditcard python -m credit_optimizer.cli
# Try: "Compare HSBC TravelOne vs Amex Platinum Travel on lounge access"
# Try: "Am I eligible for HDFC Millennia with ₹4L income?"
# Try: "Best travel card under ₹5,000 annual fee?"
```

---

## Troubleshooting

### `card_milestones` and `redemption_paths` are empty after refresh

These collections are populated by section-level routing introduced in the redesign. If they are empty:
1. Confirm the profile files contain sections with headings that include "milestone", "threshold", "anniversary", "redemption", or "transfer partner" (see §Section Headings above).
2. Check that `PYTHONPATH=src` is set — without it the scripts import the wrong `VectorStore` class.
3. Run `clear_and_refresh.py` to wipe stale chunks before re-indexing.

### Old earn rates still appearing after a devaluation notice is ingested

The update-supersedes-fact logic requires the update chunk and the base-profile chunk to share the same `(card_id, section_type)` key. Check:
1. The update notice's `card_id` in front matter exactly matches the profile's `card_id` (both must be `hdfc_millennia`, not one kebab and one snake).
2. The update notice uses a `## Earn Rates` (or similar) section heading that maps to `section_type=rewards` — matching the profile's earn-rates section.
3. The update's `effective_date` is strictly later than the profile's `effective_date`.

Verify with:
```bash
PYTHONPATH=src conda run -n creditcard python -c "
from credit_optimizer.vector_store import VectorStore
store = VectorStore()
col = store.collections['card_updates']
result = col.get(where={'card_id': 'hdfc_millennia'}, include=['metadatas'])
for m in result['metadatas']:
    print(m.get('section_type'), m.get('effective_date'), m.get('content_layer'))
"
```

### Old card data still appearing after removal

The ingestion pipeline's change-detection step deletes orphaned chunks (chunks whose ID no longer exists in the freshly-chunked document). However, if you deleted an entire card folder, there is no document to re-chunk — use the full wipe:

```bash
PYTHONPATH=src conda run -n creditcard python src/clear_and_refresh.py
```

### CLI hangs after typing a prompt

The LLM call is likely failing silently. Check:
1. Ollama is running: `curl http://localhost:11434/api/tags`
2. The model in `.env` matches what's pulled — e.g. `OLLAMA_MODEL=4skl/gemma4-e4b-mtp:latest`
3. Run the CLI with verbose logging: `STRUCTLOG_LEVEL=debug python -m credit_optimizer.cli`

### CLI reads empty vector store

If the CLI reports no cards, run `--stats` first:
```bash
PYTHONPATH=src conda run -n creditcard python src/refresh_knowledge_base.py --stats
```
If all collection counts are zero, the Chroma path in `config.py` is resolving to a different directory than where data was written. Both the ingestion script and the CLI must be run with `PYTHONPATH=src` so they use the same `config.py` and therefore the same absolute path.

### Missing card in recommendations

```bash
PYTHONPATH=src conda run -n creditcard python -c "
from credit_optimizer.registry import RegistryStore
registry = RegistryStore()
cards = registry.list_active_cards()
print([c.card_id for c in cards])
"
```

If the card is missing, register it via Pipeline 2 above.

### Numeric filter queries return no results (e.g. eligibility, fee comparisons)

Numeric filtering (`$gte`/`$lte`) only works on fields that are stored as integers or floats in chunk metadata. If `income_threshold_inr`, `annual_fee_inr`, or similar fields are missing from the profile's front matter, the filter silently returns nothing. Add the missing fields to the profile's front matter and re-ingest (see §Metadata Standards).

---

**Key Takeaway:** Edit markdown files in `knowledge_base/`, then run `PYTHONPATH=src python src/refresh_knowledge_base.py --full` from the project root. Content-hash detection means only changed sections are re-embedded — unchanged chunks are skipped automatically.
