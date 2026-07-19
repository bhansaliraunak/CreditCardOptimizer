#!/usr/bin/env python3
"""
Clear vector store and refresh from knowledge base.

Use this when you've removed cards from the knowledge base
and want to ensure the vector store only contains current data.
"""

import shutil
from pathlib import Path
from credit_optimizer.ingestion.ingestion_pipeline import IngestionPipeline
from credit_optimizer.vector_store import VectorStore
from credit_optimizer.config import settings

def clear_and_refresh():
    """Clear vector store and re-ingest from knowledge base."""
    
    print("🗑️  Clearing vector store...")
    print()
    
    # Remove the ChromaDB directory
    chroma_dir = Path(settings.chroma_persist_dir)
    if chroma_dir.exists():
        shutil.rmtree(chroma_dir)
        print("✅ Removed old vector store")
    else:
        print("ℹ️  No existing vector store found")
    
    print()
    print("🔄 Re-ingesting knowledge base...")
    print()
    
    # Re-ingest everything
    pipeline = IngestionPipeline()
    results = pipeline.ingest_directory(settings.knowledge_base_dir)
    
    # Display results
    total_chunks = sum(results.values())
    successful_files = sum(1 for count in results.values() if count > 0)
    
    print()
    print("📊 Ingestion Results:")
    print(f"  ✅ Successfully processed: {successful_files} files")
    print(f"  📦 Total chunks ingested: {total_chunks}")
    print()
    
    # Show per-file breakdown
    if results:
        print("📄 File Details:")
        for file_path, chunk_count in sorted(results.items()):
            status = "✅" if chunk_count > 0 else "❌"
            print(f"  {status} {Path(file_path).name}: {chunk_count} chunks")
        print()
    
    print("✅ Vector store cleared and refreshed!")
    print()
    print("Next steps:")
    print("  1. Test with: python src/credit_optimizer/cli.py")
    print("  2. Verify only current cards appear in recommendations")

if __name__ == "__main__":
    clear_and_refresh()

# Made with Bob
