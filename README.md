# Credit Card Optimization Engine

A RAG-powered reasoning model for credit card recommendations. This system uses a living knowledge base that continuously updates with new card information, devaluations, and offers.

## Architecture

```
NOT: A REST API with card data in JSON files.

IS:  A RAG-powered reasoning model where:
     ├── Knowledge  = Vector store (updatable, versioned card facts)
     ├── Reasoning  = Deterministic utility engine (math on retrieved facts)
     ├── Interface  = Natural language prompts (conversational, multi-turn)
     └── Learning   = Continuous document ingestion pipeline
```

## Features

- **Living Knowledge Base**: Card facts stored in vector database, continuously updated
- **Natural Language Interface**: Conversational prompts instead of structured JSON
- **Grounded Recommendations**: Every claim traced to source documents
- **Devaluation Tracking**: Automatically detects and incorporates policy changes
- **Multi-turn Conversations**: Profile builds across conversation turns
- **Explainable AI**: Clear explanations with source citations

## Setup

### Prerequisites

- Python 3.11+
- Poetry for dependency management (optional)
- **No API key required!** (See [NO_API_KEY_GUIDE.md](NO_API_KEY_GUIDE.md) for options)
  - Mock LLM (default) - No setup needed
  - Ollama - Local LLM, runs on your machine
  - Anthropic Claude - Cloud API (optional, requires API key)

### Installation

#### Option 1: Using pip (Recommended for testing)

1. Create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create `.env` file from template:
```bash
cp .env.example .env
```

3. **Choose your LLM provider** (see [NO_API_KEY_GUIDE.md](NO_API_KEY_GUIDE.md) for details):

   **Option A: Mock LLM (No API Key - Default)**
   ```bash
   # No setup needed! Mock LLM is the default
   # Or explicitly set it:
   echo "LLM_PROVIDER=mock" >> .env
   ```

   **Option B: Ollama (Local LLM - No API Key)**
   ```bash
   # Install Ollama: https://ollama.com/download
   ollama serve  # Start Ollama
   ollama pull 4skl/gemma4-e4b-mtp:latest  # Download model
   
   # Configure:
   echo "LLM_PROVIDER=ollama" >> .env
   echo "OLLAMA_MODEL=4skl/gemma4-e4b-mtp:latest" >> .env
   ```

   **Option C: Anthropic Claude (Requires API Key)**
   ```bash
   # Get API key from https://console.anthropic.com/
   echo "LLM_PROVIDER=anthropic" >> .env
   echo "ANTHROPIC_API_KEY=your_key_here" >> .env
   ```

#### Option 2: Using Poetry

1. Install dependencies:
```bash
poetry install
```

2. Create `.env` file and add your API key as above.

## Quick Start

### Step-by-Step First Run

1. **Set up environment**:
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create .env file (Mock LLM is default, no API key needed)
cp .env.example .env
# Optional: Edit .env to choose LLM provider (see NO_API_KEY_GUIDE.md)
```

2. **Ingest knowledge base**:
```bash
# Add src to Python path and run ingestion
export PYTHONPATH="${PYTHONPATH}:./src"
python3 -m credit_optimizer.ingestion.ingestion_pipeline all ./knowledge_base/
```

3. **Run the CLI**:
```bash
python3 -m credit_optimizer.cli
```

## Usage

### 1. Ingest Knowledge Base

First, ingest the credit card documents into the vector store:

```bash
# Set Python path
export PYTHONPATH="${PYTHONPATH}:./src"

# Ingest all documents in knowledge_base/
python3 -m credit_optimizer.ingestion.ingestion_pipeline all ./knowledge_base/

# Or ingest a single file
python3 -m credit_optimizer.ingestion.ingestion_pipeline file ./knowledge_base/cards/hdfc_millennia/2024-01-base-rewards.md
```

### 2. Run the CLI

Start the interactive CLI:

```bash
python3 -m credit_optimizer.cli
```

Or with Poetry:
```bash
poetry run optimize
```

### Example Conversation

```
You: I spend about ₹15k on Swiggy monthly and travel internationally twice a year

Model: Based on your spending pattern, I recommend the HDFC Millennia card...
[Detailed explanation with specific earn rates and redemption values]

You: What about the recent devaluation I heard about?

Model: Yes, there was a devaluation effective April 1, 2025...
[Explanation of changes and impact]
```

## Project Structure

```
credit_optimizer/
├── knowledge_base/          # Source documents (markdown, PDF)
│   ├── cards/              # Card reward structures
│   ├── offers/             # Limited-time offers
│   └── market/             # Market updates
├── src/credit_optimizer/
│   ├── ingestion/          # Document parsing and embedding
│   ├── vector_store/       # ChromaDB wrapper
│   ├── retrieval/          # RAG retrieval layer
│   ├── extraction/         # Structured fact extraction
│   ├── conversation/       # Profile building and intent extraction
│   ├── optimization/       # Utility calculation
│   ├── ranking/            # Recommendation ranking
│   ├── reasoning/          # Full pipeline orchestration
│   ├── explanation/        # Grounded explanation generation
│   └── cli.py             # Interactive interface
└── tests/                  # Unit and integration tests
```

## How It Works

### 1. Document Ingestion
- Parse markdown/PDF documents
- Chunk semantically (preserving card fact units)
- Embed using local sentence-transformers
- Store in ChromaDB with rich metadata

### 2. Query Processing
- Extract user intent and spending patterns
- Build targeted retrieval query
- Retrieve relevant chunks from vector store
- Extract structured facts using LLM

### 3. Utility Calculation
- Compute reward value based on user's spend
- Calculate milestone benefits
- Apply fee impact and constraints
- Rank cards by weighted utility score

### 4. Explanation Generation
- Generate natural language explanation
- Cite specific facts from retrieved chunks
- Flag recent updates/devaluations
- Provide confidence score

## Adding New Cards

1. Create a markdown file in `knowledge_base/cards/{card_name}/`:

```markdown
---
card_id: new_card_id
card_name: New Card Name
issuer: Bank Name
document_type: base_rewards
effective_date: 2024-01-01
---

# Card Name — Reward Structure

## Earn Rates
- Category: X points per ₹100
...
```

2. Ingest the document:
```bash
poetry run ingest file ./knowledge_base/cards/new_card/2024-01-base-rewards.md
```

## Handling Devaluations

When a card devalues:

1. Create a new document with `document_type: policy_update`:

```markdown
---
card_id: hdfc_millennia
document_type: policy_update
update_type: devaluation
effective_date: 2025-04-01
severity: high
---

# HDFC Millennia — Reward Rate Change

**Previous rate**: 5 CashPoints per ₹150
**New rate**: 3 CashPoints per ₹150
...
```

2. Ingest the update:
```bash
poetry run ingest file ./knowledge_base/cards/hdfc_millennia/2025-03-devaluation-notice.md
```

3. The system automatically:
   - Retrieves the update during queries
   - Extracts new rates
   - Flags `has_recent_update=True`
   - Adjusts recommendations accordingly

## Testing

Run tests:
```bash
poetry run pytest
```

## Configuration

Edit `.env` to customize:

- `LLM_MODEL`: Claude model to use (default: claude-sonnet-4-20250514)
- `RETRIEVAL_TOP_K`: Number of chunks to retrieve (default: 8)
- `RETRIEVAL_MIN_RELEVANCE`: Minimum similarity threshold (default: 0.45)
- `EMBEDDING_MODEL`: Sentence transformer model (default: all-MiniLM-L6-v2)

## License

MIT