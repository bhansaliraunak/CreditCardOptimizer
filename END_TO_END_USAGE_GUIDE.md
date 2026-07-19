# End-to-End Usage Guide
## How to Run the Credit Card Optimization Model

This guide shows you how to query the system as an end user.

---

## Quick Start (Demo Mode)

The fastest way to test the system is using the demo script with mock data:

```bash
# Navigate to project directory
cd /Users/raunakbhansali/Documents/Credit\ Cards

# Run quick demo (single query with mock LLM)
python demo_query.py --quick

# Run interactive demo (multiple queries)
python demo_query.py
```

### What the Demo Does:
1. ✅ Initializes all 10 system layers
2. ✅ Creates temporary database and vector store
3. ✅ Processes a sample query through the complete pipeline
4. ✅ Shows you the system architecture in action
5. ✅ Cleans up temporary files automatically

**Note:** The demo uses a MockLLM and empty knowledge base, so recommendations will be limited. For real recommendations, follow the Production Setup below.

---

## Production Setup (Real Data & LLM)

### Step 1: Install Dependencies

```bash
# Activate your conda environment
conda activate creditcard

# Ensure all dependencies are installed
pip install -e .
pip install anthropic  # If using Claude
# OR
pip install ollama     # If using Ollama
```

### Step 2: Configure Environment

Create a `.env` file in the project root:

```bash
# For Anthropic Claude
ANTHROPIC_API_KEY=your_api_key_here
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-4-20250514

# OR for Ollama (local)
LLM_PROVIDER=ollama
LLM_MODEL=4skl/gemma4-e4b-mtp:latest

# Database paths
CHROMA_PERSIST_DIR=./chroma_store
DB_URL=sqlite+aiosqlite:///./conversations.db
KNOWLEDGE_BASE_DIR=./knowledge_base
```

### Step 3: Prepare Knowledge Base

Create card data files in `knowledge_base/cards/`:

```bash
mkdir -p knowledge_base/cards/hdfc_millennia
mkdir -p knowledge_base/cards/axis_atlas
```

Example card file (`knowledge_base/cards/hdfc_millennia/2024-01-base-rewards.md`):

```markdown
---
card_id: hdfc_millennia
card_name: HDFC Bank Millennia Credit Card
issuer: HDFC Bank
document_type: base_rewards
effective_date: 2024-01-01
source: https://www.hdfcbank.com/millennia-card-mitc.pdf
---

# HDFC Millennia — Reward Structure

## Reward Currency
Points are called **CashPoints**. 1 CashPoint = ₹0.30 when redeemed via SmartBuy.

## Earn Rates
- Online merchants (Amazon, Flipkart, Swiggy, Zomato): **5 CashPoints per ₹150**
- Dining (offline restaurants): **5 CashPoints per ₹150**
- All other categories: **1 CashPoint per ₹150**

## Monthly Cap
Maximum 1,000 CashPoints per statement month.

## Annual Fee
₹1,000 + 18% GST = ₹1,180 effective cost.
Waived if annual spend exceeds ₹1,00,000.
```

### Step 4: Ingest Card Data

Run the ingestion pipeline to load card data into the vector store:

```python
# Create an ingestion script: ingest_cards.py
import asyncio
from pathlib import Path
from credit_optimizer.registry import RegistryStore
from credit_optimizer.vector_store import VectorStore
from credit_optimizer.ingestion import IngestionPipeline

async def ingest_all_cards():
    # Initialize components
    registry = RegistryStore(db_path="./registry.db")
    vector_store = VectorStore(persist_directory="./chroma_store")
    
    # Create ingestion pipeline
    pipeline = IngestionPipeline(
        registry_store=registry,
        vector_store=vector_store
    )
    
    # Ingest all markdown files
    knowledge_base = Path("./knowledge_base")
    for md_file in knowledge_base.rglob("*.md"):
        print(f"Ingesting: {md_file}")
        await pipeline.ingest_file(str(md_file))
    
    print("✅ Ingestion complete!")

if __name__ == "__main__":
    asyncio.run(ingest_all_cards())
```

Run it:
```bash
python ingest_cards.py
```

### Step 5: Query the System

Now you can query with real data!

#### Option A: Interactive CLI

```bash
python src/credit_optimizer/cli.py
```

Example interaction:
```
You: I spend ₹15,000 monthly on Swiggy and ₹10,000 on Amazon. Best card?

System: Based on your spending pattern...
- HDFC Millennia: ₹500/month in rewards (5 CashPoints per ₹150)
- Axis Atlas: ₹625/month in EDGE Miles (5 miles per ₹100)

Recommendation: Axis Atlas
Reason: Higher reward rate on online spending...
```

#### Option B: Python Script

```python
import asyncio
from credit_optimizer.registry import RegistryStore
from credit_optimizer.vector_store import VectorStore
from credit_optimizer.retrieval import RetrievalEngine
from credit_optimizer.extraction import FactExtractor
from credit_optimizer.optimization import OptimizationEngine
from credit_optimizer.reasoning import ReasoningOrchestrator
from credit_optimizer.reasoning.models import ReasoningContext, QueryIntent, QueryType
from credit_optimizer.optimization.models import UserProfile, Persona
from credit_optimizer.llm import get_llm

async def query_system(user_query: str):
    # Initialize system
    registry = RegistryStore(db_path="./registry.db")
    vector_store = VectorStore(persist_directory="./chroma_store")
    retrieval_engine = RetrievalEngine(
        vector_store=vector_store,
        registry_store=registry
    )
    llm = get_llm(provider="anthropic")  # or "ollama"
    fact_extractor = FactExtractor(llm_provider=llm)
    optimization_engine = OptimizationEngine()
    
    orchestrator = ReasoningOrchestrator(
        registry_store=registry,
        retrieval_engine=retrieval_engine,
        fact_extractor=fact_extractor,
        optimization_engine=optimization_engine
    )
    
    # Create query context
    context = ReasoningContext(
        original_query=user_query,
        query_intent=QueryIntent(
            query_type=QueryType.TRANSACTION_OPTIMIZATION,
            confidence=0.9
        ),
        user_profile=UserProfile(persona=Persona.REWARDS_MAXIMIZER)
    )
    
    # Process query
    result = await orchestrator.process(context)
    
    print(f"Success: {result.success}")
    print(f"Top Card: {result.top_card_name}")
    print(f"Explanation: {result.explanation}")
    print(f"Confidence: {result.confidence_score}")
    
    return result

# Run query
asyncio.run(query_system("Best card for ₹20k monthly Swiggy spend?"))
```

---

## Query Types Supported

The system handles 7 types of queries:

1. **TRANSACTION_OPTIMIZATION** - "Best card for ₹15k Swiggy spend?"
2. **ACQUISITION** - "Which card should I get next?"
3. **PORTFOLIO_REVIEW** - "Review my current cards"
4. **MILESTONE_TRACKING** - "Am I close to any milestones?"
5. **UPDATE_IMPACT** - "How does the Millennia devaluation affect me?"
6. **COMPARISON** - "Compare Atlas vs Magnus"
7. **GENERAL_INQUIRY** - "What are EDGE Miles?"

---

## Example Queries

### Transaction Optimization
```
Query: "I spend ₹15,000 on Swiggy monthly. Best card?"
System: Analyzes your spending → Retrieves card data → Calculates utility → Recommends best card
```

### Portfolio Review
```
Query: "I have Millennia and Atlas. Am I optimizing correctly?"
System: Reviews your cards → Identifies gaps → Suggests improvements
```

### Update Impact
```
Query: "Axis devalued EDGE Miles. Should I still keep Atlas?"
System: Retrieves update info → Recalculates value → Provides recommendation
```

### Milestone Tracking
```
Query: "I'm at ₹85k spend on Millennia. Worth pushing to ₹1L?"
System: Checks milestone → Calculates benefit → Advises if worth it
```

---

## Troubleshooting

### Issue: "No recommendations (knowledge base is empty)"
**Solution:** Run the ingestion pipeline to load card data (Step 4 above)

### Issue: "LLM API key not found"
**Solution:** Set `ANTHROPIC_API_KEY` or configure Ollama in `.env`

### Issue: "Import errors"
**Solution:** 
```bash
pip install -e .
pip install tiktoken anthropic chromadb sentence-transformers
```

### Issue: "ChromaDB telemetry warnings"
**Solution:** These are harmless warnings and can be ignored

---

## System Architecture

When you query the system, here's what happens:

```
Your Query
    ↓
1. Intent Extraction (What type of query?)
    ↓
2. Profile Building (What's your spending pattern?)
    ↓
3. RAG Retrieval (Get relevant card facts from vector store)
    ↓
4. Fact Extraction (LLM parses chunks into structured data)
    ↓
5. Utility Calculation (Math: which card gives best value?)
    ↓
6. Constraint Checking (Do you meet eligibility?)
    ↓
7. Ranking (Order recommendations)
    ↓
8. Explanation Generation (LLM creates grounded explanation)
    ↓
Response with Citations
```

---

## Next Steps

1. **Add More Cards:** Create markdown files for more credit cards
2. **Configure Real LLM:** Set up Anthropic Claude or Ollama
3. **Run Ingestion:** Load all card data into the system
4. **Start Querying:** Use CLI or Python scripts to get recommendations
5. **Monitor Updates:** Use the scheduler to auto-detect card changes

---

## Files You Need

- ✅ `demo_query.py` - Quick testing (already works!)
- ✅ `src/credit_optimizer/cli.py` - Interactive CLI
- 📝 `ingest_cards.py` - Create this for data ingestion
- 📝 `.env` - Create this for configuration
- 📝 `knowledge_base/` - Create card data files here

---

**Ready to start?** Run `python demo_query.py --quick` to see it in action!