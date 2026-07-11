# Data Refresh Strategy & Pipeline Guide

## Overview

This document explains how to handle new information, maintain data freshness, and ensure the system always provides up-to-date recommendations.

## Quick Start

### When You Add New Cards
```bash
python refresh_knowledge_base.py --full
```

### When You Remove Cards
```bash
# IMPORTANT: Use this to clear old data
python clear_and_refresh.py
```

### Check Current Status
```bash
python refresh_knowledge_base.py --stats
```

## System Architecture for Data Updates

### 1. **Three-Layer Data Management**

```
┌─────────────────────────────────────────────────────────────┐
│                    Knowledge Base (Source)                   │
│              ./knowledge_base/cards/*/**.md                  │
│              ./knowledge_base/offers/**.md                   │
└──────────────────────┬──────────────────────────────────────┘
                       │ Ingestion Pipeline
                       ↓
┌─────────────────────────────────────────────────────────────┐
│                  Vector Store (ChromaDB)                     │
│         Embedded chunks with metadata & timestamps           │
│    Collections: card_facts, card_updates, milestones, etc.  │
└──────────────────────┬──────────────────────────────────────┘
                       │ Retrieval + Fact Extraction
                       ↓
┌─────────────────────────────────────────────────────────────┐
│                Registry Store (SQLite)                       │
│        Card manifests, source records, freshness dates       │
│           Tracks completeness & authority tiers              │
└─────────────────────────────────────────────────────────────┘
```

## Pipelines to Trigger When New Information Arrives

### **Pipeline 1: Ingestion Pipeline** (ALWAYS REQUIRED)

**When to trigger:**
- New card is added to knowledge base
- Existing card information is updated
- Devaluation notice is published
- New offer becomes available
- Policy changes are announced

**How to trigger:**

```bash
# For a single new/updated file
python -m credit_optimizer.ingestion.ingestion_pipeline file ./knowledge_base/cards/amex_platinum_travel/amex_platinum_travel_base_rewards.md

# For all files in knowledge base (full refresh)
python -m credit_optimizer.ingestion.ingestion_pipeline all ./knowledge_base/

# For a specific card directory
python -m credit_optimizer.ingestion.ingestion_pipeline all ./knowledge_base/cards/hdfc_millennia/
```

**What it does:**
1. **Parses** markdown/PDF files
2. **Chunks** content semantically
3. **Generates embeddings** using sentence-transformers
4. **Upserts to vector store** (overwrites old chunks with same ID)
5. **Tags metadata** including:
   - `card_id`, `card_name`, `issuer`
   - `document_type` (base_rewards, policy_update, milestone, etc.)
   - `effective_date` (critical for freshness)
   - `authority_tier` (1=official, 2=verified, 3=community)
   - `content_hash` (for change detection)

### **Pipeline 2: Registry Update** (RECOMMENDED)

**When to trigger:**
- After ingestion of new card
- After significant updates to existing card
- Periodically (weekly) to recalculate completeness scores

**How to trigger:**

```python
from credit_optimizer.registry import RegistryStore
from credit_optimizer.registry.models import CardManifest
from datetime import datetime

registry = RegistryStore(db_path="./registry.db")

# Register or update card manifest
manifest = CardManifest(
    card_id="amex_platinum_travel",
    card_name="American Express Platinum Travel",
    issuer="American Express",
    card_family="Platinum",
    card_network="amex",
    reward_currency_type="issuer_points",
    completeness_score=0.85,  # Calculate based on available data
    covered_dimensions=["earn_rates", "fees", "milestones", "redemption"],
    missing_dimensions=["exclusions"],
    overall_freshness_date=datetime(2025, 5, 13),
    active=True,
    created_at=datetime.utcnow()
)

registry.register_card(manifest)
```

**What it does:**
1. **Tracks card metadata** in SQLite
2. **Calculates completeness** (what dimensions are covered)
3. **Records freshness dates** (when data was last updated)
4. **Enables filtering** (active vs inactive cards)

### **Pipeline 3: Fact Extraction** (AUTOMATIC)

**When triggered:**
- Automatically during query processing
- When reasoning engine needs structured facts

**What it does:**
1. **Retrieves relevant chunks** from vector store
2. **Extracts structured facts** using LLM:
   - Earn rates (points per ₹100)
   - Redemption values (₹ per point)
   - Milestones (spend thresholds & benefits)
   - Fees (annual, joining)
   - Active offers
3. **Validates and normalizes** data
4. **Returns structured objects** for optimization

**No manual trigger needed** - happens automatically during queries.

## Handling Older Information

### **Strategy 1: Temporal Metadata (IMPLEMENTED)**

Every chunk has an `effective_date` in metadata:

```python
metadata = {
    "card_id": "hdfc_millennia",
    "effective_date": "2025-03-15",  # When this info became valid
    "document_type": "policy_update",
    "authority_tier": 1
}
```

**Retrieval prioritizes recent data:**
- Chunks are ranked by relevance AND freshness
- Older chunks get lower authority scores
- Conflicts are resolved by preferring newer data

### **Strategy 2: Explicit Devaluation Tracking**

When a devaluation occurs:

1. **Create a new document** in knowledge base:
   ```
   knowledge_base/cards/hdfc_millennia/2025-03-devaluation-notice.md
   ```

2. **Mark document type** as `policy_update`:
   ```markdown
   ---
   document_type: policy_update
   effective_date: 2025-03-15
   change_type: devaluation
   ---
   
   HDFC Millennia devaluation effective March 15, 2025:
   - Online merchant rewards reduced from 5x to 3x
   - Dining rewards remain at 3x
   ```

3. **Ingest the update**:
   ```bash
   python -m credit_optimizer.ingestion.ingestion_pipeline file ./knowledge_base/cards/hdfc_millennia/2025-03-devaluation-notice.md
   ```

4. **System automatically**:
   - Stores update in `card_updates` collection
   - Retrieval engine detects conflicts
   - Newer data takes precedence
   - Explanation includes devaluation context

### **Strategy 3: Chunk ID Versioning**

Chunk IDs include content hash:
```python
chunk_id = f"{card_id}_{collection}_{hash(text) % 10000}"
```

**When content changes:**
- New chunk ID is generated
- Old chunk is overwritten (upsert)
- No duplicate/stale data remains

### **Strategy 4: Periodic Cleanup (RECOMMENDED)**

**Monthly maintenance:**

```python
from credit_optimizer.vector_store import VectorStore
from datetime import datetime, timedelta

store = VectorStore()

# Query for chunks older than 1 year
cutoff_date = datetime.now() - timedelta(days=365)

# Option 1: Mark as outdated in metadata
# Option 2: Delete if superseded by newer chunks
# Option 3: Archive to separate collection
```

## Best Practices for Data Freshness

### **1. Structured Knowledge Base Organization**

```
knowledge_base/
├── cards/
│   ├── hdfc_millennia/
│   │   ├── 2024-01-base-rewards.md          # Original
│   │   ├── 2025-03-devaluation-notice.md    # Update
│   │   └── 2025-05-current-benefits.md      # Latest
│   ├── amex_platinum_travel/
│   │   └── amex_platinum_travel_base_rewards.md
│   └── hsbc_travel_one/
│       └── hsbc_travelone_base_rewards.md
└── offers/
    ├── 2025-05-swiggy-hdfc-offer.md         # Time-limited
    └── 2025-06-amazon-axis-offer.md
```

### **2. Metadata Standards**

Always include in markdown frontmatter:

```markdown
---
card_id: hdfc_millennia
card_name: HDFC Millennia Credit Card
issuer: HDFC Bank
document_type: base_rewards  # or policy_update, milestone, limited_offer
effective_date: 2025-03-15
authority_tier: 1  # 1=official, 2=verified, 3=community
source_url: https://www.hdfcbank.com/millennia
---
```

### **3. Update Workflow**

When new information arrives:

```bash
# Step 1: Add/update markdown file in knowledge_base
vim knowledge_base/cards/hdfc_millennia/2025-05-current-benefits.md

# Step 2: Run ingestion
python -m credit_optimizer.ingestion.ingestion_pipeline file knowledge_base/cards/hdfc_millennia/2025-05-current-benefits.md

# Step 3: Update registry (if new card or major change)
python update_registry.py --card hdfc_millennia

# Step 4: Test query
export LLM_PROVIDER=ollama
export OLLAMA_MODEL=llama2
echo "Best card for Swiggy?" | python src/credit_optimizer/cli.py
```

### **4. Automated Monitoring (FUTURE)**

Set up scheduled jobs:

```bash
# Daily: Check for updates from official sources
0 2 * * * python -m credit_optimizer.scheduler.source_scheduler check-updates

# Weekly: Recalculate completeness scores
0 3 * * 0 python -m credit_optimizer.scheduler.source_scheduler recalculate-completeness

# Monthly: Archive old chunks
0 4 1 * * python -m credit_optimizer.scheduler.source_scheduler archive-old-data
```

## How Scoring Adapts to New Information

### **Automatic Re-scoring**

When new data is ingested:

1. **Retrieval** pulls latest chunks (by `effective_date`)
2. **Fact Extraction** generates fresh structured facts
3. **Optimization Engine** recalculates utility scores:
   ```python
   utility_score = (
       earn_value * spend_amount +
       milestone_value +
       redemption_value -
       annual_fee
   ) / annual_fee
   ```
4. **Ranking** reorders cards based on new scores
5. **Explanation** includes context about changes

### **Example: Devaluation Impact**

**Before devaluation:**
```
HDFC Millennia: 5x on online = 5 points per ₹100
Utility score: 8.5
```

**After devaluation (2025-03-15):**
```
HDFC Millennia: 3x on online = 3 points per ₹100
Utility score: 5.2
```

**System automatically:**
- Retrieves updated earn rates
- Recalculates utility score
- May recommend different card
- Explains: "Note: Devaluation in March 2025 reduced online rewards from 5x to 3x"

## Summary: Complete Refresh Workflow

```bash
# 1. Update knowledge base files
vim knowledge_base/cards/new_card/base_rewards.md

# 2. Run full ingestion
python -m credit_optimizer.ingestion.ingestion_pipeline all ./knowledge_base/

# 3. Verify ingestion
python -c "
from credit_optimizer.vector_store import VectorStore
store = VectorStore()
stats = store.get_collection_stats()
for collection, data in stats.items():
    print(f'{collection}: {data[\"count\"]} chunks')
"

# 4. Test with query
export LLM_PROVIDER=ollama
export OLLAMA_MODEL=llama2
python src/credit_optimizer/cli.py
# Enter: "Best card for ₹15,000 Swiggy spend?"

# 5. Verify recommendations reflect new data
```

## Troubleshooting

### **Issue: Old recommendations still appearing**

This happens when you've removed cards from the knowledge base but the old data is still in the vector store.

**Solution:**
```bash
# Use the clear_and_refresh script
python clear_and_refresh.py
```

**Why this happens:**
- ChromaDB persists data to disk
- The ingestion pipeline only adds/updates data, it doesn't remove deleted files
- You need to explicitly clear the vector store when removing cards

### **Issue: Conflicting information**

**Solution:**
- Check `effective_date` in metadata
- Ensure newer documents have later dates
- System automatically prefers recent data

### **Issue: Missing card in recommendations**

**Solution:**
```bash
# Check if card is registered
python -c "
from credit_optimizer.registry import RegistryStore
registry = RegistryStore()
cards = registry.list_active_cards()
print([c.card_id for c in cards])
"

# If missing, register it
python update_registry.py --card new_card_id
```

---

**Key Takeaway:** The system is designed to automatically handle data freshness through temporal metadata and retrieval ranking. Simply ingest new files, and the system will prioritize recent information in recommendations.