# Data Refresh Strategy & Pipeline Guide

## Overview

This document explains how to maintain data freshness and keep the vector store in sync with the knowledge base.

All commands are run from the **project root** (`CreditCardOptimizer/`). Path resolution is now absolute (anchored to the repo root in `config.py`), so the working directory no longer matters.

---

## Quick Reference

### Add or update a card
```bash
conda run -n creditcard python src/refresh_knowledge_base.py --full
```

### Remove a card (full wipe + re-ingest)
```bash
conda run -n creditcard python src/clear_and_refresh.py
```

### Check vector store status
```bash
conda run -n creditcard python src/refresh_knowledge_base.py --stats
```

### Run the CLI
```bash
cd src && conda run -n creditcard python -m credit_optimizer.cli
```

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Knowledge Base (Source)                   │
│            knowledge_base/cards/*/**.md                      │
│            knowledge_base/offers/**.md                       │
└──────────────────────┬──────────────────────────────────────┘
                       │ Ingestion Pipeline
                       ↓
┌─────────────────────────────────────────────────────────────┐
│                  Vector Store (ChromaDB)                     │
│         Embedded chunks with metadata & timestamps           │
│    Collections: card_facts, card_updates, milestones, etc.  │
│    Persisted at: <repo_root>/chroma_store/                  │
└──────────────────────┬──────────────────────────────────────┘
                       │ Retrieval + Fact Extraction
                       ↓
┌─────────────────────────────────────────────────────────────┐
│                Registry Store (SQLite)                       │
│        Card manifests, source records, freshness dates       │
│           Persisted at: <repo_root>/registry.db             │
└─────────────────────────────────────────────────────────────┘
```

> All paths (`chroma_store`, `knowledge_base`, `conversations.db`) resolve relative to the repo root via `src/credit_optimizer/config.py` — not the shell's working directory.

---

## Pipeline 1: Ingestion Pipeline (always required)

**Trigger when:**
- A new card is added to the knowledge base
- An existing card's markdown is updated
- A devaluation notice or policy change is published
- A new time-limited offer is added

### Full refresh (recommended)
```bash
conda run -n creditcard python src/refresh_knowledge_base.py --full
```

### Single card update
```bash
conda run -n creditcard python src/refresh_knowledge_base.py --card hsbc_travel_one
```

### Single file update
```bash
conda run -n creditcard python src/refresh_knowledge_base.py \
  --file knowledge_base/cards/hdfc_millennia/2025-03-devaluation-notice.md
```

### List available cards
```bash
conda run -n creditcard python src/refresh_knowledge_base.py --list
```

**What the pipeline does:**
1. Parses markdown files
2. Chunks content semantically
3. Generates embeddings with `all-MiniLM-L6-v2` (local, no API cost)
4. Upserts into ChromaDB (overwrites existing chunks with the same ID)
5. Tags each chunk with metadata:
   - `card_id`, `card_name`, `issuer`
   - `document_type` (`base_rewards`, `policy_update`, `milestone`, `limited_offer`)
   - `effective_date` (used for freshness ranking)
   - `authority_tier` (1 = official, 2 = verified, 3 = community)
   - `content_hash` (for change detection)

---

## Pipeline 2: Registry Update (recommended after new cards)

Run after ingesting a brand-new card to register its metadata in SQLite:

```python
from credit_optimizer.registry import RegistryStore
from credit_optimizer.registry.models import CardManifest
from datetime import datetime

registry = RegistryStore()

manifest = CardManifest(
    card_id="hsbc_travel_one",
    card_name="HSBC TravelOne Credit Card",
    issuer="HSBC",
    card_family="TravelOne",
    card_network="visa",
    reward_currency_type="issuer_points",
    completeness_score=0.90,
    covered_dimensions=["earn_rates", "fees", "milestones", "redemption", "partners"],
    missing_dimensions=[],
    overall_freshness_date=datetime(2025, 5, 1),
    active=True,
    created_at=datetime.utcnow()
)

registry.register_card(manifest)
```

**What it does:**
- Tracks card metadata and freshness dates in SQLite
- Calculates completeness scores (which knowledge dimensions are covered)
- Controls which cards appear in recommendations (`active=True/False`)

---

## Pipeline 3: Fact Extraction (automatic)

No manual trigger needed. This runs automatically during every query:

1. Retrieval pulls the most relevant chunks from ChromaDB
2. LLM extracts structured facts: earn rates, redemption values, milestones, fees
3. Optimization engine computes utility scores
4. Ranker orders cards and the explanation generator produces the response

---

## Handling Updates & Devaluations

### Adding a devaluation notice

1. Create a new file in the card's directory:
   ```
   knowledge_base/cards/hdfc_millennia/2025-03-devaluation-notice.md
   ```

2. Use `policy_update` as the document type in frontmatter:
   ```markdown
   ---
   card_id: hdfc_millennia
   card_name: HDFC Millennia Credit Card
   issuer: HDFC Bank
   document_type: policy_update
   effective_date: 2025-03-15
   change_type: devaluation
   authority_tier: 1
   source_url: https://www.hdfcbank.com/millennia
   ---

   HDFC Millennia devaluation effective March 15, 2025:
   - Online merchant rewards reduced from 5x to 3x
   - Dining rewards remain at 3x
   ```

3. Ingest it:
   ```bash
   conda run -n creditcard python src/refresh_knowledge_base.py \
     --file knowledge_base/cards/hdfc_millennia/2025-03-devaluation-notice.md
   ```

4. The system automatically:
   - Stores the update in the `card_updates` collection
   - Detects conflicts with older chunks (by `effective_date`)
   - Prefers newer data during retrieval
   - Flags `has_recent_update=True` in the CLI output

---

## Metadata Standards

Every markdown file must include this frontmatter:

```markdown
---
card_id: hdfc_millennia
card_name: HDFC Millennia Credit Card
issuer: HDFC Bank
document_type: base_rewards        # base_rewards | policy_update | milestone | limited_offer
effective_date: 2025-03-15
authority_tier: 1                  # 1=official, 2=verified, 3=community
source_url: https://www.hdfcbank.com/millennia
---
```

---

## Knowledge Base Structure

```
knowledge_base/
├── cards/
│   ├── hdfc_millennia/
│   │   ├── 2024-01-base-rewards.md           # Original facts
│   │   └── 2025-03-devaluation-notice.md     # Policy update
│   ├── amex_platinum_travel/
│   │   └── amex_platinum_travel_base_rewards.md
│   └── hsbc_travel_one/
│       ├── hsbc_travelone_base_rewards_latest.md
│       ├── hsbc_travelone_optimization_use_cases.md
│       └── hsbc_travelone_partner_blank_matrix.md
└── offers/
    └── 2025-05-swiggy-hdfc-offer.md           # Time-limited offers
```

---

## Environment Setup

Ensure your `.env` file at the project root contains:

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=4skl/gemma4-e4b-mtp:latest    # must match a model pulled in Ollama
OLLAMA_BASE_URL=http://localhost:11434
```

Verify Ollama is running and the model is available:
```bash
curl http://localhost:11434/api/tags
```

---

## Complete Refresh Workflow

```bash
# Step 1: Add or update markdown files in knowledge_base/
vim knowledge_base/cards/new_card/base_rewards.md

# Step 2: Full refresh
conda run -n creditcard python src/refresh_knowledge_base.py --full

# Step 3: Verify ingestion
conda run -n creditcard python src/refresh_knowledge_base.py --stats

# Step 4: Run the CLI and test
cd src && conda run -n creditcard python -m credit_optimizer.cli
# Prompt: "Tell me about HSBC TravelOne Card"
```

---

## Troubleshooting

### Old card data still appearing after removal

The ingestion pipeline only adds/updates — it never deletes. When you remove a card from the knowledge base, you must clear and re-ingest:

```bash
conda run -n creditcard python src/clear_and_refresh.py
```

### CLI hangs after typing a prompt

The LLM call is likely failing silently. Check:

1. Ollama is running: `curl http://localhost:11434/api/tags`
2. The model in `.env` matches what's pulled — e.g. `OLLAMA_MODEL=4skl/gemma4-e4b-mtp:latest`
3. The model name in `.env` is not the default `4skl/gemma4-e4b-mtp:latest` unless you've explicitly pulled it

### CLI reads empty vector store

If the CLI reports no cards or returns "couldn't find sufficient information", the CLI is reading a stale or empty `chroma_store`. Since `config.py` now uses absolute paths, this should not happen. If it does, run:

```bash
conda run -n creditcard python src/refresh_knowledge_base.py --stats
```
and confirm chunk counts are non-zero.

### Missing card in recommendations

```bash
conda run -n creditcard python -c "
from credit_optimizer.registry import RegistryStore
registry = RegistryStore()
cards = registry.list_active_cards()
print([c.card_id for c in cards])
"
```

If the card is missing, register it via Pipeline 2 above.

### Conflicting earn rates

Check `effective_date` in the relevant markdown files. The retrieval engine prefers newer dates. Ensure the newer document has a later `effective_date` in its frontmatter.

---

**Key Takeaway:** Add or edit markdown files in `knowledge_base/`, then run `python src/refresh_knowledge_base.py --full` from the project root. The system handles everything else automatically.
