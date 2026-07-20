# Knowledge Base Design

This document defines how credit-card knowledge is organised on disk, why the
layout is shaped this way, the naming and metadata conventions every file must
follow, and the step-by-step workflow for onboarding a new card.

The design is built around the two classification dimensions defined in
[`src/credit_optimizer/classification.py`](../src/credit_optimizer/classification.py):

- **`CardCategory`** — exactly one per card (Rewards / General Spending,
  Cashback / Online Shopping, Travel, Co-branded, Lifestyle / Dining /
  Entertainment, Fuel, Business / Corporate / SME).
- **`FeeTier`** — exactly one per card (Tier 0 Lifetime-Free … Tier 5 Ultra).

Both enums are the single source of truth. Folder names, front-matter values and
the validation tooling are all derived from them, so the taxonomy can never drift
between code and content.

---

## 1. Folder hierarchy

```
knowledge_base/
├── cards/                                  # one sub-tree per CardCategory
│   ├── rewards-general-spending/
│   ├── cashback-online-shopping/
│   │   └── hdfc-millennia/
│   │       └── profile.md                  # canonical, one card = one file
│   ├── travel/
│   │   ├── amex-platinum-travel/
│   │   │   └── profile.md
│   │   └── hsbc-travelone/
│   │       ├── profile.md
│   │       └── optimization.md             # optional card-specific supplement
│   ├── co-branded/
│   ├── lifestyle-dining-entertainment/
│   ├── fuel/
│   └── business-corporate-sme/
│
├── reference/                              # shared, cross-card content (written once)
│   ├── issuers/
│   │   ├── hdfc-bank.md
│   │   ├── american-express-india.md
│   │   └── hsbc-india.md
│   ├── transfer-partners/
│   │   └── hsbc-travelone-transfer-partners.md
│   ├── lounge-programs/
│   │   └── priority-pass.md
│   ├── fee-gst-rules/
│   │   └── india-fee-gst-rules.md
│   ├── forex-markup/
│   │   └── india-forex-markup-reference.md
│   └── insurance-programs/
│
├── updates/                                # dated, card-specific policy changes
│   └── hdfc-millennia/
│       └── 2025-04-devaluation-notice.md
│
├── offers/                                 # dated, time-limited merchant offers
│   └── 2025-05-swiggy-hdfc-offer.md
│
└── _generated/                             # auto-built discovery indexes (do not hand-edit)
    ├── by-category.md
    └── by-fee-tier.md
```

### The core idea: one physical dimension, both dimensions in metadata

A naive layout would nest `category/fee-tier/` (or the reverse), producing a
**7 × 6 = 42-folder cross-product** — mostly empty, and forcing a physical move
whenever a card's fee changes. We reject that.

Instead:

- **Category is the physical dimension.** A card's directory is
  `cards/<category>/<card-slug>/`. Category is the more semantically distinct
  retrieval axis (a travel doc reads nothing like a fuel doc) and the set is
  small, bounded and stable (exactly 7 buckets, all pre-created).
- **Fee tier is a metadata dimension.** Every card file declares `fee_tier:` in
  its YAML front-matter. Because the chunker
  ([`ingestion/chunker.py`](../src/credit_optimizer/ingestion/chunker.py)) copies
  front-matter onto every chunk, `fee_tier` (and `category`) become
  **ChromaDB chunk metadata**. Retrieval can therefore pre-filter by fee tier or
  category *before* the semantic search runs — no folder walk, no duplication.
- **Human browsing by either dimension** is served by the generated indexes in
  `_generated/`, which list every card grouped by category and by fee tier. They
  are rebuilt from front-matter, never hand-maintained.

---

## 2. How the design satisfies each hard requirement

| # | Requirement | How it is met |
|---|---|---|
| 1 | **Single, deterministic location per card** | A card's canonical file is always `cards/<category>/<card-slug>/profile.md`. Category comes from the card's own `category` field; the slug is deterministic from issuer + product name. There is exactly one `profile.md` per card, enforced by the validator. |
| 2 | **Easy discovery by category *and* fee tier without duplication** | Category = physical folder. Fee tier = front-matter → chunk metadata → retrieval filter. Neither requires copying card content. Generated indexes give humans both views. |
| 3 | **Adding a card never restructures existing folders** | All 7 category folders exist permanently. A new card is a new leaf directory `cards/<category>/<new-slug>/`. Nothing else moves. A fee change edits one metadata line — no move, because tier is not encoded in the path. |
| 4 | **Minimise duplication** | Reusable facts (issuer profile, lounge program terms, transfer-partner networks, GST/fee rules, forex reference, insurance programs) live once under `reference/` and are linked from card files instead of copy-pasted. |
| 5 | **Separate shared reference from card-specific content** | The entire `reference/` tree is card-agnostic. Card files carry only card-specific facts plus links to the relevant reference docs. |
| 6 | **RAG-optimised retrieval** | One card = one `profile.md` keeps a card's core facts in a single retrievable unit; the chunker then splits on `##` headings so each fact (earn rate, lounge, fees…) is its own ~512-token chunk. Front-matter (`category`, `fee_tier`, `card_id`, `document_type`) is promoted to chunk metadata for cheap pre-filtering before semantic search. Time-sensitive `updates/` and `offers/` are separated so stale promos don't pollute core-fact retrieval, and route to their own collections. Shared `reference/` docs are retrieved only when a query is actually about that shared topic. |
| 7 | **Consistent naming + structured metadata** | Every file uses kebab-case paths and a mandatory YAML front-matter schema (below), enforced by `scripts/validate_knowledge_base.py`. |

---

## 3. Naming conventions

| Item | Convention | Example |
|---|---|---|
| Category folder | `CardCategory.value` with `_` → `-` | `cashback-online-shopping` |
| Card slug (folder) | `<issuer-short>-<product>`, kebab-case, lowercase, no spaces | `hdfc-millennia`, `amex-platinum-travel`, `hsbc-travelone` |
| Canonical card file | always `profile.md` | `cards/travel/hsbc-travelone/profile.md` |
| Card supplement | `<topic>.md` (kebab-case) in the card folder | `optimization.md` |
| `card_id` (metadata) | snake_case, stable, matches the registry/vector store | `hsbc_travelone` |
| Update file | `updates/<card-slug>/<YYYY-MM>-<slug>.md` | `updates/hdfc-millennia/2025-04-devaluation-notice.md` |
| Offer file | `offers/<YYYY-MM>-<merchant>-<card>-offer.md` | `offers/2025-05-swiggy-hdfc-offer.md` |
| Reference file | `reference/<topic>/<slug>.md` | `reference/issuers/hdfc-bank.md` |

> **Slug vs. `card_id`.** The folder slug is kebab-case for readability;
> `card_id` is snake_case because the SQLite registry and vector store already
> key on that form (e.g. `hdfc_millennia`). The validator checks the two are the
> same string modulo `-`/`_`.

The category-folder ⇄ enum mapping is a pure transform, so no lookup table can
rot:

```
folder = CardCategory.value.replace("_", "-")
enum   = folder.replace("-", "_")
```

---

## 4. Metadata schema

### 4.1 Card `profile.md` front-matter

Required (validator fails if any are missing/empty):

```yaml
---
card_id: hsbc_travelone                 # snake_case, stable identity
card_name: HSBC TravelOne Credit Card
issuer: HSBC India
category: travel                        # a CardCategory.value
fee_tier: tier_3                        # a FeeTier.value
document_type: card_profile             # routes to the card_facts collection
joining_fee_inr: 4999
annual_fee_inr: 4999
fee_waiver_criteria: "Annual fee reversed on annual spend > ₹8,00,000"
reward_currency: Reward Points
forex_markup: "See reference/forex-markup/india-forex-markup-reference.md; card-specific value if known"
target_persona: "Frequent traveller who redeems into airline/hotel partners"
effective_date: 2026-07-19
source: https://www.hsbc.co.in/credit-cards/products/travelone/
---
```

Recommended body sections (each becomes its own retrievable chunk):
`Reward Structure`, `Lounge Benefits`, `Travel Benefits`, `Milestone Benefits`,
`Forex Markup`, `Insurance Benefits`, `Fee Waiver Criteria`, `Eligibility`,
`Pros`, `Cons`, `Competitor Cards`, and a trailing `Shared References` section
linking the relevant `reference/` docs.

`category` and `fee_tier` **must** be valid enum values, and the file **must**
sit in the folder that matches `category`. The validator additionally recomputes
the tier from `joining_fee_inr`/`annual_fee_inr` via `classify_fee_tier` and
warns on a mismatch.

### 4.2 Update / offer front-matter

```yaml
---
card_id: hdfc_millennia
document_type: policy_update            # or: limited_offer
effective_date: 2025-04-01              # offers use valid_from / valid_until
severity: high                         # policy_update only
source: https://...
---
```

`document_type` drives collection routing in
[`ingestion_pipeline.py`](../src/credit_optimizer/ingestion/ingestion_pipeline.py):
`card_profile`/`base_rewards` → `card_facts`, `policy_update` → `card_updates`,
`milestone` → `card_milestones`, `limited_offer` → `merchant_offers`,
`redemption` → `redemption_paths`.

### 4.3 Reference front-matter

```yaml
---
document_type: reference
reference_type: issuer                  # issuer | transfer_partners | lounge_program | fee_gst | forex | insurance
title: HDFC Bank — Issuer Profile
source: https://...
---
```

Reference docs deliberately carry **no `card_id`** — they are card-agnostic and
retrieved on topic relevance, then cited by card files.

---

## 5. Onboarding a new card

1. **Determine the category.** Pick the single dominant value proposition and map
   it to a `CardCategory`. If unsure, `classify_category(card_name, …)` in
   `classification.py` suggests one from the card name / reward currency /
   co-brand partner.
2. **Determine the fee tier.** Take the higher of joining and annual fee
   (excluding GST) and run `classify_fee_tier(joining, annual)` — or read the
   band straight off the `FeeTier` enum.
3. **Create the file.** `cards/<category>/<issuer-product>/profile.md`, where the
   category folder is `category.replace("_","-")`. All 7 category folders already
   exist, so nothing is restructured.
4. **Fill in metadata.** Complete the section 4.1 front-matter. Set
   `document_type: card_profile`. Choose a stable snake_case `card_id`.
5. **Write body sections** for the per-card fields (rewards, lounge, travel,
   milestones, forex, insurance, eligibility, pros, cons, competitors).
6. **Reuse, don't duplicate.** For issuer-wide facts, lounge programs (Priority
   Pass), transfer-partner networks, GST/fee rules, forex reference or insurance
   programs, **link** the matching `reference/` doc in a `Shared References`
   section instead of pasting the text. Create the reference doc if it doesn't
   exist yet.
7. **Add dated docs separately.** A devaluation → `updates/<slug>/<YYYY-MM>-…md`;
   a promo → `offers/<YYYY-MM>-…md`. These never go inside `profile.md`.
8. **Validate.** Run `python scripts/validate_knowledge_base.py`. It fails on
   missing/invalid metadata, an unknown category/fee tier, or a file in the wrong
   category folder, and warns on a fee/tier mismatch. This is the
   minimal-manual-effort gate that catches misplacement before ingestion.
9. **Rebuild indexes & ingest.** `python scripts/validate_knowledge_base.py
   --write-index` regenerates `_generated/`; then
   `python src/refresh_knowledge_base.py --card <card_id>` (or `--full`)
   re-embeds the changes.

---

## 6. Validation tooling

[`scripts/validate_knowledge_base.py`](../scripts/validate_knowledge_base.py)
imports the enums from `classification.py` and checks, for every card file:

- all required front-matter keys are present and non-empty;
- `category` is a valid `CardCategory` and `fee_tier` a valid `FeeTier`;
- the file lives in the category folder its `category` declares;
- the folder slug and `card_id` agree (modulo `-`/`_`);
- exactly one `profile.md` exists per card folder;
- **warn** if `classify_fee_tier(joining, annual)` disagrees with `fee_tier`.

Reference and update/offer files are checked for their lighter schemas. With
`--write-index` the script also regenerates the `_generated/` browse-by-category
and browse-by-fee-tier indexes. `tests/test_knowledge_base_structure.py` runs the
validator in-process so CI fails on any misplaced or under-specified card.
