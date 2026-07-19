# RAG Pipeline Debugging & Inspection Guide

> **Audience:** Developers investigating how knowledge is stored, retrieved, and consumed by the Ollama model during inference.  
> **Stack:** ChromaDB · `sentence-transformers/all-MiniLM-L6-v2` · LangChain text splitters · Ollama (`/api/chat`) · Pydantic-Settings · structlog

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Environment & Configuration Verification](#2-environment--configuration-verification)
3. [Stage 1 — Document Ingestion](#3-stage-1--document-ingestion)
4. [Stage 2 — Chunking](#4-stage-2--chunking)
5. [Stage 3 — Metadata Extraction & Tagging](#5-stage-3--metadata-extraction--tagging)
6. [Stage 4 — Embedding Generation](#6-stage-4--embedding-generation)
7. [Stage 5 — Storage in ChromaDB](#7-stage-5--storage-in-chromadb)
8. [Stage 6 — Retrieval Pipeline](#8-stage-6--retrieval-pipeline)
9. [Stage 7 — Prompt Construction](#9-stage-7--prompt-construction)
10. [Stage 8 — Ollama Inference](#10-stage-8--ollama-inference)
11. [End-to-End Trace Script](#11-end-to-end-trace-script)
12. [Common Failure Modes & Fixes](#12-common-failure-modes--fixes)
13. [Quick-Reference Cheat Sheet](#13-quick-reference-cheat-sheet)

---

## 1. Architecture Overview

```
knowledge_base/
  cards/hdfc_millennia/2024-01-base-rewards.md
  cards/hsbc_travel_one/hsbc_travelone_base_rewards_latest.md
  offers/2025-05-swiggy-hdfc-offer.md
        │
        ▼
  DocumentParser          src/credit_optimizer/ingestion/parser.py
  (Markdown / PDF / URL)
        │  text + frontmatter metadata
        ▼
  SemanticChunker         src/credit_optimizer/ingestion/chunker.py
  (MarkdownHeader → RecursiveChar)
        │  list[DocumentChunk]
        ▼
  Embedder                src/credit_optimizer/ingestion/embedder.py
  (SentenceTransformer all-MiniLM-L6-v2, 384-dim, normalized)
        │  list[list[float]]
        ▼
  VectorStore.upsert()    src/credit_optimizer/vector_store/store.py
  ChromaDB PersistentClient → chroma_store/
  Collections: card_facts | card_updates | card_milestones
               merchant_offers | redemption_paths
        │
        ▼  (at query time)
  RetrievalEngine         src/credit_optimizer/retrieval/retriever.py
  8-step pipeline:
    1. Query formulation
    2. Multi-collection semantic search
    3. Relevance filtering  (min_similarity=0.20 default)
    4. Authority-aware ranking  (semantic 0.5 + authority 0.3 + recency 0.2)
    5. Deduplication
    6. Conflict detection
    7. Completeness scoring
    8. Final selection (top_k=8 default)
        │  RetrievalResult.as_context_string()
        ▼
  GroundedExplanationGenerator  src/credit_optimizer/explanation/generator.py
  Builds structured prompt → OllamaLLM.generate()
        │
        ▼
  Ollama /api/chat  (model: 4skl/gemma4-e4b-mtp:latest, stream: false)
        │
        ▼
  Final text response
```

---

## 2. Environment & Configuration Verification

### 2.1 Check active settings

Settings are loaded from `.env` at the repo root by
[`src/credit_optimizer/config.py`](src/credit_optimizer/config.py) via Pydantic-Settings.

```python
# Run from the repo root
python - <<'EOF'
from credit_optimizer.config import settings
print(f"LLM provider      : {settings.llm_provider}")
print(f"Ollama model      : {settings.ollama_model}")
print(f"Ollama base URL   : {settings.ollama_base_url}")
print(f"Embedding model   : {settings.embedding_model}")
print(f"Chroma persist dir: {settings.chroma_persist_dir}")
print(f"Knowledge base dir: {settings.knowledge_base_dir}")
print(f"Retrieval top_k   : {settings.retrieval_top_k}")
print(f"Min relevance     : {settings.retrieval_min_relevance}")
EOF
```

**Expected output** (if `.env` uses defaults):
```
LLM provider      : ollama
Ollama model      : 4skl/gemma4-e4b-mtp:latest
Ollama base URL   : http://localhost:11434
Embedding model   : all-MiniLM-L6-v2
Chroma persist dir: /abs/path/to/repo/chroma_store
Knowledge base dir: /abs/path/to/repo/knowledge_base
Retrieval top_k   : 8
Min relevance     : 0.20
```

> **Troubleshoot:** If `chroma_persist_dir` shows a relative path, the
> `_resolve_paths` model-validator in `config.py` did not run — check that
> Python can import `pydantic_settings`.

### 2.2 Verify Ollama is running

```bash
# Check the Ollama process
curl -s http://localhost:11434/api/tags | python3 -m json.tool
```

**Expected:** JSON listing installed models including `4skl/gemma4-e4b-mtp:latest` (or whichever
model is set in `OLLAMA_MODEL`).

```bash
# Smoke-test a generation
curl -s -X POST http://localhost:11434/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "4skl/gemma4-e4b-mtp:latest",
    "stream": false,
    "messages": [{"role": "user", "content": "Say hello"}]
  }' | python3 -m json.tool
```

**Expected:** `message.content` contains the model's reply.

### 2.3 Verify embedding model downloads

```python
python - <<'EOF'
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("all-MiniLM-L6-v2")
vec = m.encode("test", normalize_embeddings=True)
print(f"Embedding dim: {len(vec)}")   # Expected: 384
print(f"First 5 values: {vec[:5]}")
EOF
```

---

## 3. Stage 1 — Document Ingestion

### Source: [`src/credit_optimizer/ingestion/parser.py`](src/credit_optimizer/ingestion/parser.py)

The [`DocumentParser.parse()`](src/credit_optimizer/ingestion/parser.py) method
accepts a file path or URL and returns `(text, metadata)`.

| Source format | Handler | Key behaviour |
|---|---|---|
| `.md` / `.txt` | `_parse_markdown()` | Strips YAML frontmatter; returns body only |
| `.pdf` | `_parse_pdf()` | Concatenates page text via `pypdf` |
| `http(s)://` | `_parse_url()` | Fetches HTML, strips `<nav>/<header>/<footer>`, converts to Markdown via `markdownify` |

### 3.1 Inspect what the parser extracts

```python
python - <<'EOF'
from credit_optimizer.ingestion.parser import DocumentParser

parser = DocumentParser()
text, meta = parser.parse("knowledge_base/cards/hdfc_millennia/2024-01-base-rewards.md")

print("=== METADATA FROM FRONTMATTER ===")
for k, v in meta.items():
    print(f"  {k}: {v}")

print(f"\n=== TEXT (first 500 chars) ===")
print(text[:500])
print(f"\n=== Total length: {len(text)} chars ===")
EOF
```

**Expected metadata** for `2024-01-base-rewards.md`:
```
card_id: hdfc_millennia
card_name: HDFC Bank Millennia Credit Card
issuer: HDFC Bank
document_type: base_rewards
effective_date: 2024-01-01
source: https://www.hdfcbank.com/...
source_path: /abs/path/to/knowledge_base/cards/hdfc_millennia/2024-01-base-rewards.md
file_name: 2024-01-base-rewards.md
```

> **What this tells you:** Every field in the YAML `---` frontmatter becomes
> a metadata key that will be stored alongside each chunk in ChromaDB. Missing
> fields here mean missing filter capability at retrieval time.

### 3.2 Run ingestion and watch structured logs

```bash
# Ingest a single file with verbose output
cd /path/to/repo
python -m credit_optimizer.ingestion.ingestion_pipeline file \
    knowledge_base/cards/hdfc_millennia/2024-01-base-rewards.md
```

```bash
# Ingest the entire knowledge base
python src/refresh_knowledge_base.py --full
```

```bash
# Ingest only one card's directory
python src/refresh_knowledge_base.py --card hdfc_millennia
```

**Expected log lines** (structlog JSON):
```json
{"event": "ingesting_document", "path": "knowledge_base/.../2024-01-base-rewards.md"}
{"event": "ingestion_complete", "path": "...", "chunks": 12, "collection": "card_facts"}
```

> If `chunks: 0` is logged with `event: no_chunks_produced`, the document
> body after frontmatter stripping was empty or all sections were < 50 chars.

---

## 4. Stage 2 — Chunking

### Source: [`src/credit_optimizer/ingestion/chunker.py`](src/credit_optimizer/ingestion/chunker.py)

**Two-pass strategy:**
1. `MarkdownHeaderTextSplitter` splits on `##` (section) and `###` (subsection) — preserves topic boundaries.
2. `RecursiveCharacterTextSplitter` sub-splits sections longer than 600 chars (chunk_size=512, overlap=64).

Sections shorter than 50 chars or sub-chunks shorter than 30 chars are dropped.

### 4.1 Inspect chunk boundaries for a document

```python
python - <<'EOF'
from credit_optimizer.ingestion.parser import DocumentParser
from credit_optimizer.ingestion.chunker import SemanticChunker

parser  = DocumentParser()
chunker = SemanticChunker()

text, meta = parser.parse("knowledge_base/cards/hdfc_millennia/2024-01-base-rewards.md")
chunks = chunker.chunk(text, meta)

print(f"Total chunks: {len(chunks)}\n")
for i, c in enumerate(chunks):
    print(f"--- Chunk {i} ---")
    print(f"  chunk_id : {c.chunk_id}")
    print(f"  length   : {len(c.text)} chars")
    print(f"  section  : {c.metadata.get('section', 'N/A')}")
    print(f"  subsection: {c.metadata.get('subsection', 'N/A')}")
    print(f"  text     : {c.text[:120]}...")
    print()
EOF
```

**Expected for `2024-01-base-rewards.md`** (roughly 12 chunks):
```
--- Chunk 0 ---
  chunk_id : .../2024-01-base-rewards.md::0
  length   : 127 chars
  section  : Reward Currency
  text     : Points are called CashPoints. 1 CashPoint = ₹0.30 when redeemed...

--- Chunk 1 ---
  chunk_id : .../2024-01-base-rewards.md::1
  length   : 340 chars
  section  : Earn Rates
  text     : Online merchants (Amazon, Flipkart, Myntra, Swiggy, Zomato,...
```

> **Troubleshoot:** If a section you care about is missing (e.g. "Exclusions"),
> check whether it starts with `##` — the splitter only triggers on `##`/`###`
> headers.  Also verify the section body is ≥ 50 characters.

### 4.2 Check the chunk_id format

```
{source_path}::{chunk_index}
```

Example: `knowledge_base/cards/hdfc_millennia/2024-01-base-rewards.md::3`

This ID is used as the ChromaDB document ID, so re-ingesting the same file
upserts (overwrites) rather than duplicates.

---

## 5. Stage 3 — Metadata Extraction & Tagging

### Sources: [`src/credit_optimizer/ingestion/metadata_tagger.py`](src/credit_optimizer/ingestion/metadata_tagger.py), [`src/credit_optimizer/ingestion/models.py`](src/credit_optimizer/ingestion/models.py)

Every chunk carries a **20-field** `ChunkMetadata` object across 4 dimensions:

| Dimension | Fields | Purpose |
|---|---|---|
| **Identity** | `card_id`, `card_name`, `issuer`, `card_family`, `card_network`, `co_brand_partner`, `co_brand_loyalty_program`, `reward_currency_type` | Filter by card or issuer |
| **Topic** | `document_type`, `topic_primary`, `topic_tags`, `spend_categories`, `benefit_type`, `benefit_category` | Filter by what a chunk is about |
| **Time** | `effective_date`, `expiry_date`, `update_type`, `severity`, `supersedes_doc` | Recency ranking and conflict detection |
| **Provenance** | `source_type`, `source_url`, `authority_tier`, `confidence`, `last_verified` | Authority-aware ranking |

Plus one cross-cutting field: `query_intent` (comma-separated applicable query types).

### 5.1 Inspect raw metadata on a freshly chunked document

```python
python - <<'EOF'
from credit_optimizer.ingestion.parser import DocumentParser
from credit_optimizer.ingestion.chunker import SemanticChunker
import json

parser  = DocumentParser()
chunker = SemanticChunker()

text, meta = parser.parse("knowledge_base/cards/hdfc_millennia/2024-01-base-rewards.md")
chunks = chunker.chunk(text, meta)

print("=== Metadata for Chunk 0 ===")
print(json.dumps(chunks[0].metadata, indent=2, default=str))
EOF
```

**Expected output** (SimpleChunker path — sourced from frontmatter + header):
```json
{
  "card_id": "hdfc_millennia",
  "card_name": "HDFC Bank Millennia Credit Card",
  "issuer": "HDFC Bank",
  "document_type": "base_rewards",
  "effective_date": "2024-01-01",
  "section": "Reward Currency",
  "chunk_index": 0,
  "source_path": "/abs/path/.../2024-01-base-rewards.md",
  "file_name": "2024-01-base-rewards.md"
}
```

> **Note:** The `SemanticChunker` used in `IngestionPipeline` inherits metadata
> from the parser's frontmatter output.  The richer 20-field `ChunkMetadata`
> is produced by `MetadataTagger` (used in the full pipeline path through
> `RegistryStore`). When ingesting directly via `ingest_file`, only frontmatter
> fields + header labels are stored.

### 5.2 Verify authority tier inference

```python
python - <<'EOF'
from credit_optimizer.ingestion.metadata_tagger import MetadataTagger

tagger = MetadataTagger()
topic = tagger._infer_topic_from_text(
    "Earn 5 CashPoints per ₹150 on online merchants",
    section_title="Earn Rates"
)
print(f"Primary topic: {topic}")   # Expected: earn_rates
EOF
```

---

## 6. Stage 4 — Embedding Generation

### Source: [`src/credit_optimizer/ingestion/embedder.py`](src/credit_optimizer/ingestion/embedder.py)

- Model: **`all-MiniLM-L6-v2`** (384-dimensional dense vectors, L2-normalized).
- Loaded once and cached via `@lru_cache(maxsize=1)` — no repeated disk I/O.
- Embeddings are **normalized** (`normalize_embeddings=True`) so cosine similarity
  equals dot product.

### 6.1 Embed a chunk and inspect the vector

```python
python - <<'EOF'
from credit_optimizer.ingestion.embedder import Embedder
import numpy as np

embedder = Embedder()

texts = [
    "Earn 5 CashPoints per ₹150 on dining",
    "Maximum 1,000 CashPoints per statement month",
    "Annual fee ₹1,000 waived on ₹1,00,000 annual spend",
]
embeddings = embedder.embed_batch(texts)

for i, (t, e) in enumerate(zip(texts, embeddings)):
    vec = np.array(e)
    print(f"[{i}] text   : {t[:60]}")
    print(f"     dim    : {len(e)}")
    print(f"     norm   : {np.linalg.norm(vec):.6f}")   # Should be ~1.0
    print(f"     first 5: {vec[:5].round(4)}")
    print()
EOF
```

**Expected:** Each vector has dimension 384, norm ≈ 1.0.

### 6.2 Measure semantic similarity between two texts

```python
python - <<'EOF'
import numpy as np
from credit_optimizer.ingestion.embedder import Embedder

embedder = Embedder()

query   = "Which card is best for dining in restaurants?"
chunk_a = "Earn 5 CashPoints per ₹150 on dining"
chunk_b = "Annual fee ₹1,000 waived on ₹1,00,000 annual spend"

q, a, b = embedder.embed_batch([query, chunk_a, chunk_b])

q, a, b = np.array(q), np.array(a), np.array(b)
sim_a = float(np.dot(q, a))   # cosine similarity (both normalized)
sim_b = float(np.dot(q, b))

print(f"Similarity query↔dining chunk : {sim_a:.4f}")
print(f"Similarity query↔fee chunk    : {sim_b:.4f}")
print(f"dining chunk should score higher: {sim_a > sim_b}")
EOF
```

> **Troubleshoot:** If `sim_a < sim_b`, the embedding model is not capturing
> the domain vocabulary well — consider swapping to a domain-specific model
> by changing `EMBEDDING_MODEL=` in `.env`.

---

## 7. Stage 5 — Storage in ChromaDB

### Sources: [`src/credit_optimizer/vector_store/store.py`](src/credit_optimizer/vector_store/store.py), [`src/credit_optimizer/vector_store/collections.py`](src/credit_optimizer/vector_store/collections.py)

ChromaDB is initialized as a **`PersistentClient`** at `chroma_store/`
(resolved to an absolute path from the repo root).

Five collections, each using **cosine distance** (`hnsw:space: cosine`):

| Collection | Contains |
|---|---|
| `card_facts` | Core reward structures, earn rates, fees, exclusions |
| `card_updates` | Policy changes, devaluations, enhancements |
| `card_milestones` | Milestone tiers and benefit structures |
| `merchant_offers` | Limited-time merchant offers and discounts |
| `redemption_paths` | Transfer partners, award charts, redemption value tables |

Collection routing is determined by `document_type` in metadata:
- `base_rewards` → `card_facts`
- `policy_update` → `card_updates`
- `milestone` → `card_milestones`
- `limited_offer` → `merchant_offers`
- `redemption` → `redemption_paths`

### 7.1 Check how many chunks are in each collection

```python
python - <<'EOF'
from credit_optimizer.vector_store.vector_store import VectorStore

store = VectorStore()
stats = store.get_collection_stats()

print("=== Collection Statistics ===")
total = 0
for name, data in stats.items():
    count = data["count"]
    total += count
    print(f"  {name:<25} {count:>5} chunks")
print(f"  {'TOTAL':<25} {total:>5} chunks")

print("\n=== Unique card_ids in card_facts ===")
card_ids = store.get_all_card_ids()
for cid in sorted(card_ids):
    print(f"  - {cid}")
EOF
```

Or use the built-in script:
```bash
python src/refresh_knowledge_base.py --stats
```

**Expected** (after full refresh):
```
=== Collection Statistics ===
  card_facts                   28 chunks
  card_updates                  3 chunks
  card_milestones               0 chunks
  merchant_offers               5 chunks
  redemption_paths              0 chunks
  TOTAL                        36 chunks

=== Unique card_ids in card_facts ===
  - hdfc_millennia
  - hsbc_travel_one
```

### 7.2 Peek at a specific chunk by ID

```python
python - <<'EOF'
from credit_optimizer.vector_store.vector_store import VectorStore

store = VectorStore()

# Replace with an actual chunk_id from your store
chunk_id = "knowledge_base/cards/hdfc_millennia/2024-01-base-rewards.md::1"
chunk = store.get_chunk(chunk_id, "card_facts")

if chunk:
    print(f"chunk_id : {chunk['chunk_id']}")
    print(f"text     : {chunk['text'][:200]}")
    print(f"metadata : {chunk['metadata']}")
else:
    print("Chunk not found")
EOF
```

### 7.3 List all chunks in a collection with their metadata

```python
python - <<'EOF'
import chromadb
from credit_optimizer.config import settings

client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
col    = client.get_collection("card_facts")

result = col.get(include=["documents", "metadatas"])

print(f"Total chunks in card_facts: {len(result['ids'])}\n")

for doc_id, text, meta in zip(result["ids"], result["documents"], result["metadatas"]):
    print(f"ID       : {doc_id}")
    print(f"card_id  : {meta.get('card_id', 'N/A')}")
    print(f"section  : {meta.get('section', 'N/A')}")
    print(f"text     : {text[:100]}...")
    print()
EOF
```

### 7.4 Raw ChromaDB directory inspection

```bash
ls -lh chroma_store/
# Expect: chroma.sqlite3 and UUID-named subdirectories (one per collection)

# View the SQLite schema
sqlite3 chroma_store/chroma.sqlite3 ".tables"
# Expected tables: collections, embeddings, embedding_metadata, etc.

# Count chunks per collection at the SQLite level
sqlite3 chroma_store/chroma.sqlite3 \
  "SELECT c.name, COUNT(e.id) FROM collections c
   LEFT JOIN embeddings e ON e.collection_id = c.id
   GROUP BY c.name;"
```

---

## 8. Stage 6 — Retrieval Pipeline

### Source: [`src/credit_optimizer/retrieval/retriever.py`](src/credit_optimizer/retrieval/retriever.py)

The `RetrievalEngine.retrieve()` method executes **8 sequential steps**:

| Step | Code path | What it does |
|---|---|---|
| 1 | Caller | Builds `RetrievalQuery` |
| 2 | `_multi_collection_retrieval` | Embeds query, runs `col.query()` on all 5 collections |
| 3 | `_relevance_filtering` | Drops chunks with `similarity < min_similarity` (default 0.20) |
| 4 | `_authority_aware_ranking` | Computes `composite = sem×0.5 + auth×0.3 + recency×0.2` |
| 5 | `_deduplication` | Removes duplicate chunk_ids |
| 6 | `_conflict_detection` | Detects same card+topic from different authority tiers |
| 7 | `_completeness_scoring` | Scores % of expected topic dimensions covered |
| 8 | Final selection | Takes `primary_chunks[:top_k]` |

**Composite score formula:**
```
composite = (semantic_similarity × 0.5)
          + (authority_score_normalized × 0.3)
          + (recency_score × 0.2)

authority_score_normalized = (1/tier − 1/6) / (1 − 1/6)
# Tier 1 → 1.0,  Tier 6 → 0.0
```

### 8.1 Run retrieval and inspect every step

```python
python - <<'EOF'
import asyncio
from credit_optimizer.vector_store.vector_store import VectorStore
from credit_optimizer.registry.store import RegistryStore
from credit_optimizer.retrieval.retriever import RetrievalEngine
from credit_optimizer.retrieval.models import RetrievalQuery
from credit_optimizer.config import settings

# Wire up dependencies
store    = VectorStore()
registry = RegistryStore(db_path=str(__import__("pathlib").Path(settings.chroma_persist_dir).parent / "registry.db"))
engine   = RetrievalEngine(vector_store=store, registry_store=registry)

query = RetrievalQuery(
    query_text  = "Which card earns the most points on dining at restaurants?",
    top_k       = 8,
    min_similarity = 0.20,
)

result = engine.retrieve(query)

print(f"=== RETRIEVAL RESULT ===")
print(f"Total retrieved (before filter) : {result.total_retrieved}")
print(f"Filtered out (below threshold)  : {result.total_filtered}")
print(f"Deduplicated                     : {result.total_deduplicated}")
print(f"Primary chunks returned          : {len(result.primary_chunks)}")
print(f"Context chunks returned          : {len(result.context_chunks)}")
print(f"Completeness score               : {result.completeness_score}%")
print(f"Has conflicts                    : {result.has_conflicts}")
print(f"Data freshness                   : {result.data_freshness_days} days")
print()

print("=== PRIMARY CHUNKS (ordered by composite score) ===")
for i, chunk in enumerate(result.primary_chunks):
    print(f"[{i+1}] {chunk.card_name}  •  {chunk.topic_primary}")
    print(f"     chunk_id  : {chunk.chunk_id}")
    print(f"     similarity: {chunk.semantic_similarity:.4f}")
    print(f"     authority : tier {chunk.authority_tier}  score={chunk.authority_score:.3f}")
    print(f"     recency   : {chunk.recency_score:.3f}")
    print(f"     composite : {chunk.composite_score:.4f}")
    print(f"     text      : {chunk.content[:140]}...")
    print()

if result.has_conflicts:
    print("=== CONFLICTS DETECTED ===")
    for c in result.conflicts:
        print(f"  Card: {c.card_id}  Topic: {c.topic}")
        print(f"  Primary  (tier {c.primary_authority}): {c.primary_chunk_id}")
        print(f"  Conflict (tier {c.conflicting_authority}): {c.conflicting_chunk_id}")
        print(f"  {c.description}")
EOF
```

### 8.2 Test metadata-filtered retrieval

```python
python - <<'EOF'
from credit_optimizer.retrieval.models import RetrievalQuery
from credit_optimizer.vector_store import CollectionName

query = RetrievalQuery(
    query_text  = "dining earn rate",
    card_ids    = ["hdfc_millennia"],           # Only HDFC Millennia chunks
    collections = [CollectionName.CARD_FACTS],  # Only card_facts collection
    top_k       = 5,
    min_similarity = 0.15,
)
print(query.model_dump_json(indent=2))
EOF
```

> **Use case:** Narrow retrieval to a single card to verify its data was
> ingested correctly, before asking cross-card comparison queries.

### 8.3 Inspect the full context string sent to the LLM

```python
python - <<'EOF'
# (after running the retrieval snippet above, with `result` in scope)
context_str = result.as_context_string()
print(context_str)
EOF
```

**Expected format:**
```
=== PRIMARY CHUNKS ===

[Chunk 1] HDFC Bank Millennia Credit Card (card_facts)
Authority: Tier 2 | Similarity: 0.78
Content: Online merchants (Amazon, Flipkart, Myntra, Swiggy, Zomato, BookMyShow, Cult.fit, Uber): 5 CashPoints per ₹150 spent. Dining (offline restaurants): 5 CashPoints per ₹150 spent...

[Chunk 2] HDFC Bank Millennia Credit Card (card_facts)
Authority: Tier 2 | Similarity: 0.61
Content: Maximum 1,000 CashPoints per statement month across all categories...

=== METADATA ===
Completeness: 60%
Has gaps: true
Conflicts: 0
```

> This exact string (or a structured variant of it) becomes the `prompt`
> argument passed to `OllamaLLM.generate()`.

---

## 9. Stage 7 — Prompt Construction

### Source: [`src/credit_optimizer/explanation/generator.py`](src/credit_optimizer/explanation/generator.py)

The `GroundedExplanationGenerator.generate()` method assembles two strings:

#### System prompt (static)

```
You are a credit card advisor. Generate a recommendation explanation using ONLY the facts provided below.

CRITICAL RULES:
1. Use ONLY the information provided in the "Card facts" section.
2. Do NOT mention or compare with any credit card that is not included in the provided facts.
...
10. Keep the explanation concise (2–3 paragraphs maximum).
11. Use the ₹ symbol for Indian Rupees.
12. Return only the recommendation explanation. Do not include headings, bullet points, or meta commentary.
```

#### User prompt (dynamic, built from `RankingResult` + `ExtractedCardFacts`)

```
User asked: Which card is best for dining?

Top recommendation: HDFC Bank Millennia Credit Card
Utility score: 0.82

Card facts:
Earn rates:
  - dining: 5 points_per_100_inr CashPoints per ₹100
  - groceries: 5 points_per_100_inr CashPoints per ₹100
  - online: 5 points_per_100_inr CashPoints per ₹100

Best redemption: SmartBuy portal as statement credit at ₹0.30 per point

Milestones:
  - Spend ₹30,000: ₹1,000 gift voucher (quarterly)

Annual fee: ₹1,000

Utility breakdown:
  - Reward value: 4.2
  - Milestone value: 2.1
  - Fee impact: -0.8
```

### 9.1 Intercept the exact prompt sent to Ollama

The cleanest way is to add a temporary print statement, or inspect the call
at the HTTP level:

```python
python - <<'EOF'
# Monkey-patch OllamaLLM to print before it sends
import credit_optimizer.llm.base as llm_mod

_orig = llm_mod.OllamaLLM.generate

async def _debug_generate(self, system, prompt, max_tokens=1000):
    print("=" * 60)
    print("SYSTEM PROMPT:")
    print(system)
    print("\nUSER PROMPT:")
    print(prompt)
    print("=" * 60)
    return await _orig(self, system, prompt, max_tokens)

llm_mod.OllamaLLM.generate = _debug_generate

# Now run your normal query — the prompt will be printed before Ollama sees it
EOF
```

### 9.2 Replay the Ollama API call directly

Once you have the system and user prompt strings, you can replay the exact
request that the app sends:

```bash
curl -s -X POST http://localhost:11434/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "4skl/gemma4-e4b-mtp:latest",
    "stream": false,
    "options": {"num_predict": 1000},
    "messages": [
      {
        "role": "system",
        "content": "You are a credit card advisor. Use ONLY the facts provided..."
      },
      {
        "role": "user",
        "content": "User asked: Which card is best for dining?..."
      }
    ]
  }' | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['message']['content'])"
```

---

## 10. Stage 8 — Ollama Inference

### Source: [`src/credit_optimizer/llm/base.py`](src/credit_optimizer/llm/base.py)

`OllamaLLM.generate()` uses `aiohttp` to call `POST /api/chat` with:

```json
{
  "model":   "4skl/gemma4-e4b-mtp:latest",
  "stream":  false,
  "options": {"num_predict": 1000},
  "messages": [
    {"role": "system",  "content": "<EXPLANATION_SYSTEM_PROMPT>"},
    {"role": "user",    "content": "<assembled context>"}
  ]
}
```

The response path is `result["message"]["content"]`.

### 10.1 Monitor Ollama server logs

```bash
# If Ollama runs as a systemd service
journalctl -u ollama -f

# If Ollama was started manually
# Logs appear in the terminal where `ollama serve` runs
```

### 10.2 Check model pull and health

```bash
# List available models
ollama list

# Pull a model if missing
ollama pull 4skl/gemma4-e4b-mtp:latest

# Run a quick inference test from CLI
ollama run 4skl/gemma4-e4b-mtp:latest "What is 2 + 2?"
```

### 10.3 Inspect token usage and timing

```bash
# stream:true gives per-token stats in the final chunk
curl -s -X POST http://localhost:11434/api/chat \
  -H "Content-Type: application/json" \
  -d '{"model":"4skl/gemma4-e4b-mtp:latest","stream":true,"messages":[{"role":"user","content":"Hello"}]}' \
  | tail -1 | python3 -m json.tool
```

**The last streaming object contains:**
```json
{
  "done": true,
  "total_duration": 3821000000,
  "load_duration":  812000000,
  "prompt_eval_count": 42,
  "eval_count": 87,
  "eval_duration": 2000000000
}
```

> `eval_count` is the number of tokens generated.
> `prompt_eval_count` is the number of tokens in the prompt.
> Use these to tune `num_predict` (= `max_tokens` in the codebase).

---

## 11. End-to-End Trace Script

The following self-contained script traces the complete path for a single
user query, printing the output of every pipeline stage.

```python
#!/usr/bin/env python3
"""
End-to-end RAG pipeline trace.
Usage: python rag_trace.py "Which card is best for online shopping?"
"""

import sys
import asyncio
import numpy as np
from pathlib import Path

def main(query_text: str):
    from credit_optimizer.config import settings
    from credit_optimizer.ingestion.embedder import Embedder
    from credit_optimizer.vector_store.vector_store import VectorStore
    from credit_optimizer.retrieval.models import RetrievalQuery

    SEP = "=" * 70

    # ── Step 1: Embed the query ───────────────────────────────────────────
    print(f"\n{SEP}")
    print("STEP 1: EMBEDDING QUERY")
    print(SEP)
    embedder = Embedder()
    q_vec = embedder.embed(query_text)
    print(f"Query : {query_text}")
    print(f"Dim   : {len(q_vec)}")
    print(f"Norm  : {np.linalg.norm(q_vec):.6f}")

    # ── Step 2: Query the vector store directly ───────────────────────────
    print(f"\n{SEP}")
    print("STEP 2: RAW CHROMADB QUERY  (top_k=5 per collection)")
    print(SEP)
    store = VectorStore()

    for coll_name in ["card_facts", "card_updates", "merchant_offers"]:
        raw = store.query(
            collection     = coll_name,
            query_embedding= q_vec,
            top_k          = 5,
        )
        print(f"\n  Collection: {coll_name}  ({len(raw)} results)")
        for r in raw:
            sim = 1 - r["distance"]   # store.py returns distance; vector_store.py returns similarity
            print(f"    [{sim:.4f}] {r['metadata'].get('card_id','?')} | "
                  f"{r['metadata'].get('section','?')} | "
                  f"{r['text'][:80]}...")

    # ── Step 3: Run the full RetrievalEngine pipeline ─────────────────────
    print(f"\n{SEP}")
    print("STEP 3: FULL RETRIEVAL ENGINE PIPELINE")
    print(SEP)
    from credit_optimizer.registry.store import RegistryStore
    from credit_optimizer.retrieval.retriever import RetrievalEngine

    registry = RegistryStore(
        db_path=str(Path(settings.chroma_persist_dir).parent / "registry.db")
    )
    engine = RetrievalEngine(vector_store=store, registry_store=registry)

    rq     = RetrievalQuery(query_text=query_text, top_k=settings.retrieval_top_k,
                            min_similarity=settings.retrieval_min_relevance)
    result = engine.retrieve(rq)

    print(f"Total retrieved : {result.total_retrieved}")
    print(f"After filtering : {result.total_retrieved - result.total_filtered}")
    print(f"After dedup     : {result.total_retrieved - result.total_filtered - result.total_deduplicated}")
    print(f"Primary chunks  : {len(result.primary_chunks)}")
    print(f"Completeness    : {result.completeness_score}%")

    # ── Step 4: Show context string ───────────────────────────────────────
    print(f"\n{SEP}")
    print("STEP 4: CONTEXT STRING  (as sent to LLM)")
    print(SEP)
    print(result.as_context_string())

    # ── Step 5: Show what Ollama would receive ────────────────────────────
    print(f"\n{SEP}")
    print("STEP 5: OLLAMA REQUEST PAYLOAD (JSON)")
    print(SEP)
    from credit_optimizer.explanation.generator import EXPLANATION_SYSTEM_PROMPT
    import json
    payload = {
        "model": settings.ollama_model,
        "stream": False,
        "options": {"num_predict": 1000},
        "messages": [
            {"role": "system", "content": EXPLANATION_SYSTEM_PROMPT},
            {"role": "user",   "content": f"User asked: {query_text}\n\n"
                                          + result.as_context_string()},
        ]
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False)[:2000])
    print("... (truncated)")

    print(f"\n{SEP}")
    print("TRACE COMPLETE")
    print(SEP)


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "Which card gives the most points on dining?"
    main(q)
```

Run it:
```bash
python rag_trace.py "Which card is best for online shopping?"
```

---

## 12. Common Failure Modes & Fixes

### 12.1 No chunks returned for any query

**Symptom:** `Total retrieved: 0` in the retrieval result.

**Diagnosis:**
```python
python src/refresh_knowledge_base.py --stats
```

**Fix:**
```bash
python src/clear_and_refresh.py
```

Verify the knowledge base directory is non-empty:
```bash
find knowledge_base/ -name "*.md" | wc -l
```

---

### 12.2 Chunks exist but similarity scores are very low (< 0.2)

**Symptom:** All chunks filtered out by the relevance threshold.

**Diagnosis:**
```python
python - <<'EOF'
from credit_optimizer.ingestion.embedder import Embedder
from credit_optimizer.vector_store.vector_store import VectorStore
import numpy as np

store    = VectorStore()
embedder = Embedder()

q_vec  = embedder.embed("dining rewards cashback")
chunks = store.query("card_facts", q_vec, top_k=10)
for c in chunks:
    sim = c.get("similarity", 1 - c.get("distance", 1))
    print(f"  {sim:.4f}  {c['text'][:60]}")
EOF
```

**Fix options:**
- Lower `RETRIEVAL_MIN_RELEVANCE` in `.env` (e.g., `0.10`).
- Rephrase the query to use vocabulary present in the knowledge base.
- Check that the same `EMBEDDING_MODEL` was used for both ingestion and querying
  (changing the model mid-run invalidates all stored vectors — run
  `python src/clear_and_refresh.py` to rebuild).

---

### 12.3 Ollama returns `connection refused` or times out

**Symptom:** `Exception: Ollama connection failed`

**Diagnosis:**
```bash
curl http://localhost:11434/api/tags
```

**Fix:**
```bash
ollama serve &          # Start Ollama daemon in background
ollama pull 4skl/gemma4-e4b-mtp:latest      # Ensure model is present
```

---

### 12.4 Wrong chunks retrieved (off-topic results)

**Symptom:** Retrieval returns fee/eligibility chunks when user asks about earn rates.

**Diagnosis:** Query the specific topic directly with a metadata filter:
```python
from credit_optimizer.retrieval.models import RetrievalQuery
rq = RetrievalQuery(
    query_text   = "dining earn rate",
    topic_primary= "earn_rates",          # Force topic filter
    top_k        = 5,
)
```

**Fix:** Re-ingest documents with proper `topic_primary` metadata set in the
frontmatter, or lower `min_similarity` so broader context chunks are included.

---

### 12.5 Stale data — old earn rates appearing after a policy change

**Symptom:** Recommendations cite outdated rates.

**Diagnosis:**
```python
python - <<'EOF'
import chromadb
from credit_optimizer.config import settings

client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
col = client.get_collection("card_facts")

# Check effective_dates in store
result = col.get(
    where    = {"card_id": "hdfc_millennia"},
    include  = ["metadatas"],
)
for m in result["metadatas"]:
    print(m.get("effective_date"), m.get("document_type"), m.get("file_name"))
EOF
```

**Fix:**
```bash
# Add the new document to knowledge_base, then:
python src/refresh_knowledge_base.py --card hdfc_millennia
# Or for a clean slate:
python src/clear_and_refresh.py
```

---

### 12.6 Duplicate chunks after re-ingesting

**Symptom:** `stats` shows unexpectedly high chunk counts.

**Explanation:** `VectorStore.upsert()` uses the `chunk_id`
(`{source_path}::{chunk_index}`) as the ChromaDB document ID. As long as the
source file path and chunk index are stable, re-ingestion overwrites in place.
Duplicates appear only if the same content is stored under different IDs
(e.g., if the file was moved or renamed).

**Fix:**
```bash
python src/clear_and_refresh.py    # Wipes chroma_store/ and rebuilds
```

---

### 12.7 `collection not found` error

**Symptom:** `KeyError` or ChromaDB `InvalidCollection` when querying.

**Diagnosis:**
```python
import chromadb
from credit_optimizer.config import settings
client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
print([c.name for c in client.list_collections()])
```

**Fix:** The collections are auto-created by `VectorStore._ensure_collections()`
on init. If missing, re-initialize:
```python
from credit_optimizer.vector_store.store import VectorStore
VectorStore()   # This creates all 5 collections if absent
```

---

## 13. Quick-Reference Cheat Sheet

```
# ── Ingestion ────────────────────────────────────────────────────────────
python src/clear_and_refresh.py                   # Wipe + full rebuild
python src/refresh_knowledge_base.py --full       # Full rebuild (no wipe)
python src/refresh_knowledge_base.py --card hdfc_millennia  # One card
python src/refresh_knowledge_base.py --file knowledge_base/offers/...md
python src/refresh_knowledge_base.py --list       # List all KB cards
python src/refresh_knowledge_base.py --stats      # Collection counts

# ── Vector Store Inspection ──────────────────────────────────────────────
sqlite3 chroma_store/chroma.sqlite3 ".tables"
sqlite3 chroma_store/chroma.sqlite3 \
  "SELECT c.name, COUNT(e.id) FROM collections c
   LEFT JOIN embeddings e ON e.collection_id=c.id GROUP BY c.name;"

# ── Ollama Health ────────────────────────────────────────────────────────
curl http://localhost:11434/api/tags
ollama list
ollama serve
ollama pull 4skl/gemma4-e4b-mtp:latest

# ── Config ───────────────────────────────────────────────────────────────
cat .env
python -c "from credit_optimizer.config import settings; print(settings.model_dump())"

# ── Embedding Dim Check ───────────────────────────────────────────────────
python -c "from sentence_transformers import SentenceTransformer; \
           m=SentenceTransformer('all-MiniLM-L6-v2'); \
           print(m.get_sentence_embedding_dimension())"

# ── End-to-End Trace ─────────────────────────────────────────────────────
python rag_trace.py "Which card earns most on dining?"
```

---

*Made with IBM Bob*
