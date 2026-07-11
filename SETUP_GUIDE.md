# Setup and Testing Guide

## Prerequisites Check

Before starting, verify you have:
- Python 3.11+ installed
- pip package manager
- Git (optional, for version control)

Check your Python version:
```bash
python3 --version
```

## Installation Steps

### 1. Verify Project Structure

Run the structure test to ensure all files are in place:

```bash
python3 test_structure.py
```

Expected output:
```
✅ All structure checks passed!
```

### 2. Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate  # On macOS/Linux
# OR
venv\Scripts\activate     # On Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- anthropic (Claude API)
- chromadb (vector database)
- sentence-transformers (embeddings)
- langchain-text-splitters (chunking)
- pydantic (data validation)
- rich (CLI formatting)
- And other dependencies...

**Note**: First installation may take 5-10 minutes as it downloads ML models.

### 4. Configure Environment

```bash
# Copy the example env file
cp .env.example .env

# Edit .env and add your Anthropic API key
# Get your key from: https://console.anthropic.com/
```

Your `.env` should look like:
```
ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxxx
```

### 5. Set Python Path

```bash
export PYTHONPATH="${PYTHONPATH}:./src"
```

Add this to your shell profile (~/.bashrc or ~/.zshrc) to make it permanent:
```bash
echo 'export PYTHONPATH="${PYTHONPATH}:./src"' >> ~/.bashrc
source ~/.bashrc
```

## Testing the System

### Test 1: Verify Imports

```bash
python3 -c "import sys; sys.path.insert(0, 'src'); from credit_optimizer.config import settings; print('Config loaded successfully')"
```

### Test 2: Ingest Knowledge Base

```bash
python3 -m credit_optimizer.ingestion.ingestion_pipeline all ./knowledge_base/
```

Expected output:
```
✓ Ingested X chunks from Y files
```

This creates a `chroma_store/` directory with the vector database.

### Test 3: Verify Vector Store

```bash
python3 -c "
import sys
sys.path.insert(0, 'src')
from credit_optimizer.vector_store.store import VectorStore
store = VectorStore()
cards = store.get_all_card_ids()
print(f'Cards in database: {cards}')
"
```

Expected output:
```
Cards in database: ['hdfc_millennia', 'axis_atlas']
```

### Test 4: Run the CLI

```bash
python3 -m credit_optimizer.cli
```

Try these example queries:
1. "I spend ₹15k on Swiggy monthly"
2. "I travel internationally twice a year"
3. "Which card should I use?"
4. Type `profile` to see inferred profile
5. Type `quit` to exit

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'credit_optimizer'"

**Solution**: Set PYTHONPATH:
```bash
export PYTHONPATH="${PYTHONPATH}:./src"
```

### Issue: "ModuleNotFoundError: No module named 'anthropic'"

**Solution**: Install dependencies:
```bash
pip install -r requirements.txt
```

### Issue: "pydantic_settings.BaseSettings not found"

**Solution**: This is expected before installing dependencies. The structure test only checks syntax, not runtime imports.

### Issue: "No API key found"

**Solution**: 
1. Create `.env` file: `cp .env.example .env`
2. Add your Anthropic API key to `.env`
3. Verify: `cat .env | grep ANTHROPIC_API_KEY`

### Issue: "No chunks found for card"

**Solution**: Ingest the knowledge base first:
```bash
python3 -m credit_optimizer.ingestion.ingestion_pipeline all ./knowledge_base/
```

### Issue: ChromaDB errors

**Solution**: Delete and recreate the vector store:
```bash
rm -rf chroma_store/
python3 -m credit_optimizer.ingestion.ingestion_pipeline all ./knowledge_base/
```

## Development Workflow

### Adding a New Card

1. Create markdown file in `knowledge_base/cards/{card_name}/`:
```markdown
---
card_id: new_card
card_name: New Card Name
issuer: Bank Name
document_type: base_rewards
effective_date: 2024-01-01
---

# Card Details
...
```

2. Ingest the new document:
```bash
python3 -m credit_optimizer.ingestion.ingestion_pipeline file ./knowledge_base/cards/new_card/2024-01-base.md
```

3. Verify ingestion:
```bash
python3 -c "
import sys
sys.path.insert(0, 'src')
from credit_optimizer.vector_store.store import VectorStore
store = VectorStore()
print(store.get_all_card_ids())
"
```

### Adding a Devaluation Notice

1. Create update document:
```markdown
---
card_id: hdfc_millennia
document_type: policy_update
update_type: devaluation
effective_date: 2025-04-01
severity: high
---

# Devaluation Details
...
```

2. Ingest and test:
```bash
python3 -m credit_optimizer.ingestion.ingestion_pipeline file ./knowledge_base/cards/hdfc_millennia/2025-04-devaluation.md
python3 -m credit_optimizer.cli
```

## Performance Notes

- **First run**: Slow (downloads ML models, ~500MB)
- **Subsequent runs**: Fast (models cached)
- **Ingestion**: ~2-5 seconds per document
- **Query response**: ~3-5 seconds (includes LLM calls)

## Next Steps

Once everything is working:

1. Add more card documents to `knowledge_base/`
2. Customize weights in `src/credit_optimizer/optimization/weights.py`
3. Adjust retrieval parameters in `.env`
4. Build a web interface (optional)
5. Add more test cases

## Support

For issues:
1. Check this guide's troubleshooting section
2. Verify all dependencies are installed
3. Check that `.env` file exists with valid API key
4. Review error messages carefully

## System Requirements

- **Disk Space**: ~2GB (ML models + dependencies)
- **RAM**: 4GB minimum, 8GB recommended
- **CPU**: Any modern CPU (GPU not required)
- **Network**: Required for first-time model downloads and API calls