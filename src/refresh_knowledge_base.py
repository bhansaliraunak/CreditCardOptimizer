#!/usr/bin/env python3
"""
Knowledge Base Refresh Script

Refreshes the vector store with updated card information from the knowledge base.
Handles both full refresh and incremental updates.

Usage:
    # Full refresh (recommended after adding new cards)
    python refresh_knowledge_base.py --full

    # Incremental update (for specific card)
    python refresh_knowledge_base.py --card hdfc_millennia

    # Update specific file
    python refresh_knowledge_base.py --file knowledge_base/cards/hdfc_millennia/2025-03-devaluation-notice.md
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime
from credit_optimizer.ingestion.ingestion_pipeline import IngestionPipeline
from credit_optimizer.vector_store import VectorStore
from credit_optimizer.registry import RegistryStore
from credit_optimizer.registry.models import CardManifest
from credit_optimizer.config import settings
import structlog

log = structlog.get_logger()


def full_refresh(knowledge_base_path: str = "./knowledge_base"):
    """
    Perform a full refresh of the vector store.
    
    This will:
    1. Ingest all markdown files from knowledge base
    2. Update vector store with new embeddings
    3. Display statistics
    """
    print("🔄 Starting full knowledge base refresh...")
    print()
    
    pipeline = IngestionPipeline()
    kb_path = Path(knowledge_base_path)
    
    if not kb_path.exists():
        print(f"❌ Knowledge base directory not found: {kb_path}")
        sys.exit(1)
    
    # Ingest all files
    results = pipeline.ingest_directory(kb_path)
    
    # Display results
    total_chunks = sum(results.values())
    successful_files = sum(1 for count in results.values() if count > 0)
    failed_files = sum(1 for count in results.values() if count == 0)
    
    print()
    print("📊 Ingestion Results:")
    print(f"  ✅ Successfully processed: {successful_files} files")
    print(f"  ❌ Failed: {failed_files} files")
    print(f"  📦 Total chunks ingested: {total_chunks}")
    print()
    
    # Show per-file breakdown
    if results:
        print("📄 File Details:")
        for file_path, chunk_count in sorted(results.items()):
            status = "✅" if chunk_count > 0 else "❌"
            print(f"  {status} {Path(file_path).name}: {chunk_count} chunks")
        print()
    
    print("✅ Full refresh complete!")
    print()
    print("📊 To view current statistics, run:")
    print("  python refresh_knowledge_base.py --stats")
    print()
    print("Next steps:")
    print("  1. Test with a query: python src/credit_optimizer/cli.py")
    print("  2. Verify recommendations reflect updated data")


def incremental_update(card_id: str, knowledge_base_path: str = "./knowledge_base"):
    """
    Update a specific card's information.
    
    Args:
        card_id: Card identifier (e.g., 'hdfc_millennia')
        knowledge_base_path: Path to knowledge base directory
    """
    print(f"🔄 Updating card: {card_id}...")
    print()
    
    pipeline = IngestionPipeline()
    kb_path = Path(knowledge_base_path)
    card_dir = kb_path / "cards" / card_id
    
    if not card_dir.exists():
        print(f"❌ Card directory not found: {card_dir}")
        print(f"Available cards:")
        cards_dir = kb_path / "cards"
        if cards_dir.exists():
            for card_path in sorted(cards_dir.iterdir()):
                if card_path.is_dir():
                    print(f"  - {card_path.name}")
        sys.exit(1)
    
    # Ingest all files for this card
    results = pipeline.ingest_directory(card_dir)
    
    total_chunks = sum(results.values())
    print(f"✅ Updated {card_id}: {total_chunks} chunks ingested")
    print()
    
    # Show files processed
    for file_path, chunk_count in sorted(results.items()):
        print(f"  - {Path(file_path).name}: {chunk_count} chunks")
    print()


def update_single_file(file_path: str):
    """
    Update a single file.
    
    Args:
        file_path: Path to the file to ingest
    """
    path = Path(file_path)
    
    if not path.exists():
        print(f"❌ File not found: {path}")
        sys.exit(1)
    
    print(f"🔄 Ingesting file: {path.name}...")
    print()
    
    pipeline = IngestionPipeline()
    chunk_count = pipeline.ingest_file(path)
    
    print(f"✅ Ingested {chunk_count} chunks from {path.name}")
    print()


def list_cards(knowledge_base_path: str = "./knowledge_base"):
    """List all available cards in the knowledge base."""
    kb_path = Path(knowledge_base_path)
    cards_dir = kb_path / "cards"
    
    if not cards_dir.exists():
        print(f"❌ Cards directory not found: {cards_dir}")
        sys.exit(1)
    
    print("📋 Available Cards:")
    print()
    
    for card_path in sorted(cards_dir.iterdir()):
        if card_path.is_dir():
            # Count files in card directory
            md_files = list(card_path.glob("*.md"))
            print(f"  📁 {card_path.name}")
            for md_file in md_files:
                print(f"     - {md_file.name}")
    print()


def show_stats():
    """Display current vector store statistics."""
    print("📊 Current Vector Store Statistics:")
    print()
    
    store = VectorStore()
    stats = store.get_collection_stats()
    
    for collection, data in stats.items():
        print(f"  {collection}:")
        print(f"    - Chunks: {data['count']}")
    print()
    
    # Show unique cards
    card_ids = store.get_all_card_ids()
    print(f"  Total unique cards: {len(card_ids)}")
    if card_ids:
        print(f"  Cards: {', '.join(sorted(card_ids))}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Refresh knowledge base and update vector store",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full refresh of entire knowledge base
  python refresh_knowledge_base.py --full

  # Update specific card
  python refresh_knowledge_base.py --card hdfc_millennia

  # Update single file
  python refresh_knowledge_base.py --file knowledge_base/cards/hdfc_millennia/2025-03-devaluation-notice.md

  # List available cards
  python refresh_knowledge_base.py --list

  # Show current statistics
  python refresh_knowledge_base.py --stats
        """
    )
    
    parser.add_argument(
        "--full",
        action="store_true",
        help="Perform full refresh of entire knowledge base"
    )
    
    parser.add_argument(
        "--card",
        type=str,
        help="Update specific card (e.g., hdfc_millennia)"
    )
    
    parser.add_argument(
        "--file",
        type=str,
        help="Update single file"
    )
    
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available cards"
    )
    
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show current vector store statistics"
    )
    
    parser.add_argument(
        "--kb-path",
        type=str,
        default=settings.knowledge_base_dir,
        help=f"Path to knowledge base directory (default: {settings.knowledge_base_dir})"
    )
    
    args = parser.parse_args()
    
    # Execute requested action
    if args.full:
        full_refresh(args.kb_path)
    elif args.card:
        incremental_update(args.card, args.kb_path)
    elif args.file:
        update_single_file(args.file)
    elif args.list:
        list_cards(args.kb_path)
    elif args.stats:
        show_stats()
    else:
        parser.print_help()
        print()
        print("💡 Tip: Start with --list to see available cards, then use --full for a complete refresh")


if __name__ == "__main__":
    main()

# Made with Bob
