# Running Without an API Key

This guide explains how to use the Credit Card Optimizer without needing an Anthropic API key.

## Quick Start (No API Key Required)

The system now supports **three LLM providers**:

1. **Mock LLM** (default) - No API key needed, perfect for testing
2. **Ollama** - Local LLM, runs on your machine
3. **Anthropic Claude** - Cloud-based, requires API key

### Option 1: Mock LLM (Recommended for Testing)

The Mock LLM is the **default provider** and requires zero setup. It generates intelligent responses based on prompt patterns without calling any external APIs.

**Setup:**
```bash
# No setup needed! Just don't set LLM_PROVIDER or set it to "mock"
export LLM_PROVIDER=mock

# Or create a .env file:
echo "LLM_PROVIDER=mock" > .env
```

**Run the system:**
```bash
# Install dependencies
pip install -r requirements.txt

# Ingest knowledge base
export PYTHONPATH="${PYTHONPATH}:./src"
python3 -m credit_optimizer.ingestion.ingestion_pipeline all ./knowledge_base/

# Start the CLI
python3 -m credit_optimizer.cli
```

**What Mock LLM Can Do:**
- ✅ Extract user intents from natural language
- ✅ Parse spending patterns and preferences
- ✅ Extract card facts from documents
- ✅ Generate recommendation explanations
- ✅ Handle multi-turn conversations

**Limitations:**
- Responses are template-based, not truly intelligent
- Cannot handle complex or unusual queries
- Limited to predefined response patterns
- Best for testing and development

### Option 2: Ollama (Local LLM)

Ollama runs a real LLM locally on your machine. This provides better quality responses than Mock LLM without needing cloud API keys.

**Setup:**

1. **Install Ollama:**
   ```bash
   # macOS
   brew install ollama
   
   # Linux
   curl -fsSL https://ollama.com/install.sh | sh
   
   # Windows: Download from https://ollama.com/download
   ```

2. **Start Ollama service:**
   ```bash
   ollama serve
   ```

3. **Pull a model** (in a new terminal):
   ```bash
   # Pull the configured model
   ollama pull 4skl/gemma4-e4b-mtp:latest
   
   # Or try other models:
   ollama pull mistral      # Mistral 7B
   ollama pull codellama    # Code-focused
   ollama pull llama3       # Latest Llama 3
   ```

4. **Configure the system:**
   ```bash
   # Set environment variables
   export LLM_PROVIDER=ollama
   export OLLAMA_MODEL=4skl/gemma4-e4b-mtp:latest
   export OLLAMA_BASE_URL=http://localhost:11434
   
   # Or create a .env file:
   cat > .env << EOF
   LLM_PROVIDER=ollama
   OLLAMA_MODEL=4skl/gemma4-e4b-mtp:latest
   OLLAMA_BASE_URL=http://localhost:11434
   EOF
   ```

5. **Run the system:**
   ```bash
   # Install dependencies
   pip install -r requirements.txt
   
   # Ingest knowledge base
   export PYTHONPATH="${PYTHONPATH}:./src"
   python3 -m credit_optimizer.ingestion.ingestion_pipeline all ./knowledge_base/
   
   # Start the CLI
   python3 -m credit_optimizer.cli
   ```

**Ollama Benefits:**
- ✅ Real LLM with intelligent responses
- ✅ Runs completely offline
- ✅ No API costs
- ✅ Privacy-preserving (data stays local)
- ✅ Multiple model options

**Requirements:**
- ~8GB RAM minimum (16GB recommended)
- ~4-7GB disk space per model
- Modern CPU (GPU optional but faster)

**Recommended Models:**
- `4skl/gemma4-e4b-mtp:latest` - Good balance of quality and speed
- `mistral` - Faster, still high quality
- `llama3` - Latest, best quality (larger)

### Option 3: Anthropic Claude (Requires API Key)

For production use with the highest quality responses, use Anthropic Claude.

**Setup:**

1. **Get an API key:**
   - Sign up at https://console.anthropic.com/
   - Create an API key in the dashboard
   - Note: Requires payment method

2. **Configure the system:**
   ```bash
   export LLM_PROVIDER=anthropic
   export ANTHROPIC_API_KEY=your_api_key_here
   export LLM_MODEL=claude-3-5-sonnet-20241022
   
   # Or create a .env file:
   cat > .env << EOF
   LLM_PROVIDER=anthropic
   ANTHROPIC_API_KEY=your_api_key_here
   LLM_MODEL=claude-3-5-sonnet-20241022
   EOF
   ```

3. **Run the system** (same as above)

## Comparison Table

| Feature | Mock LLM | Ollama | Anthropic |
|---------|----------|--------|-----------|
| **Setup Time** | Instant | 10-15 min | 5 min |
| **API Key Required** | ❌ No | ❌ No | ✅ Yes |
| **Internet Required** | ❌ No | ❌ No | ✅ Yes |
| **Cost** | Free | Free | ~$3-15/1M tokens |
| **Response Quality** | Basic | Good | Excellent |
| **Speed** | Instant | 1-5 sec | 1-3 sec |
| **Privacy** | Local | Local | Cloud |
| **RAM Required** | Minimal | 8GB+ | Minimal |
| **Best For** | Testing | Development | Production |

## Troubleshooting

### Mock LLM Issues

**Problem:** Responses seem generic or incorrect
- **Solution:** This is expected - Mock LLM uses templates. For better quality, use Ollama or Anthropic.

### Ollama Issues

**Problem:** `Connection refused` error
- **Solution:** Make sure Ollama is running: `ollama serve`

**Problem:** Model not found
- **Solution:** Pull the model first: `ollama pull 4skl/gemma4-e4b-mtp:latest`

**Problem:** Slow responses
- **Solution:** Try a smaller model like `mistral` or add more RAM

**Problem:** Out of memory
- **Solution:** Close other applications or use a smaller model

### General Issues

**Problem:** Import errors
- **Solution:** Install dependencies: `pip install -r requirements.txt`

**Problem:** Module not found
- **Solution:** Set PYTHONPATH: `export PYTHONPATH="${PYTHONPATH}:./src"`

## Switching Between Providers

You can easily switch between providers by changing the `LLM_PROVIDER` environment variable:

```bash
# Use Mock LLM (no API key)
export LLM_PROVIDER=mock
python3 -m credit_optimizer.cli

# Use Ollama (local LLM)
export LLM_PROVIDER=ollama
python3 -m credit_optimizer.cli

# Use Anthropic (cloud API)
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY=your_key
python3 -m credit_optimizer.cli
```

## Recommendations

- **For Testing/Development:** Start with Mock LLM, then upgrade to Ollama
- **For Personal Use:** Use Ollama with `4skl/gemma4-e4b-mtp:latest` or `mistral`
- **For Production:** Use Anthropic Claude for best quality
- **For Privacy:** Use Mock LLM or Ollama (both run locally)

## Next Steps

1. Choose your provider (Mock, Ollama, or Anthropic)
2. Follow the setup instructions above
3. Run the ingestion pipeline to load knowledge base
4. Start the CLI and begin optimizing your credit cards!

For more details, see the main [README.md](README.md) and [SETUP_GUIDE.md](SETUP_GUIDE.md).