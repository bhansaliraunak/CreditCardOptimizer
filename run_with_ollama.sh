#!/bin/bash
# Run the credit card optimizer with Ollama

export LLM_PROVIDER=ollama
export OLLAMA_MODEL=4skl/gemma4-e4b-mtp:latest
export OLLAMA_URL=http://localhost:11434

echo "Testing Ollama connection..."
if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "✓ Ollama is running"
else
    echo "✗ Ollama is not running. Please start it with: ollama serve"
    exit 1
fi

echo ""
echo "Running credit card optimizer with Ollama..."
python test_with_ollama.py

# Made with Bob
