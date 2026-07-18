#!/usr/bin/env python3
"""
Demo script to query the Credit Card Optimization System

This script demonstrates how to:
1. Initialize all system components
2. Ask questions about credit cards
3. Get recommendations based on spending patterns

Usage:
    python demo_query.py                    # Interactive mode
    python demo_query.py --quick            # Quick demo with example query
"""

import asyncio
import tempfile
from pathlib import Path

# Import all required components
from credit_optimizer.registry import RegistryStore
from credit_optimizer.vector_store import VectorStore
from credit_optimizer.retrieval import RetrievalEngine
from credit_optimizer.extraction import FactExtractor
from credit_optimizer.optimization import OptimizationEngine
from credit_optimizer.reasoning import ReasoningOrchestrator
from credit_optimizer.conversation import ConversationManager
from credit_optimizer.reasoning.models import ReasoningContext, QueryIntent, QueryType
from credit_optimizer.optimization.models import UserProfile, Persona
from credit_optimizer.llm import get_llm


async def initialize_system():
    """Initialize all system components."""
    print("Initializing Credit Card Optimization System...")
    print()
    
    # Create temporary directories for demo
    temp_dir = Path(tempfile.mkdtemp(prefix="cc_demo_"))
    registry_db = temp_dir / "registry.db"
    chroma_dir = temp_dir / "chroma"
    
    print(f"📁 Using temporary directory: {temp_dir}")
    print()
    
    # 1. Initialize Registry Store
    print("1/6 Initializing Registry Store...")
    registry = RegistryStore(db_path=str(registry_db))
    
    # 2. Initialize Vector Store
    print("2/6 Initializing Vector Store...")
    vector_store = VectorStore(persist_directory=str(chroma_dir))
    
    # 3. Initialize Retrieval Engine
    print("3/6 Initializing Retrieval Engine...")
    retrieval_engine = RetrievalEngine(
        vector_store=vector_store,
        registry_store=registry,
    )
    
    # 4. Initialize LLM (using Mock for demo)
    print("4/6 Initializing LLM (Mock mode for demo)...")
    llm = get_llm(provider="mock")
    
    # 5. Initialize Fact Extractor
    print("5/6 Initializing Fact Extractor...")
    fact_extractor = FactExtractor(llm_provider=llm)
    
    # 6. Initialize Optimization Engine
    print("6/6 Initializing Optimization Engine...")
    optimization_engine = OptimizationEngine()
    
    # 7. Initialize Orchestrator
    print("✓ Initializing Orchestrator...")
    orchestrator = ReasoningOrchestrator(
        registry_store=registry,
        retrieval_engine=retrieval_engine,
        fact_extractor=fact_extractor,
        optimization_engine=optimization_engine,
    )
    
    # 8. Initialize Conversation Manager
    conversation_manager = ConversationManager()
    
    print()
    print("✅ System initialized successfully!")
    print()
    
    return orchestrator, conversation_manager, temp_dir


async def demo_query_interactive():
    """Run interactive demo."""
    
    print("=" * 70)
    print("Credit Card Optimization System - Interactive Demo")
    print("=" * 70)
    print()
    
    # Initialize system
    orchestrator, conversation_manager, temp_dir = await initialize_system()
    
    # Example queries
    example_queries = [
        "Which card should I use for dining at restaurants?",
        "I want to book a flight. Which card gives the best rewards?",
        "Compare HDFC Millennia vs Axis Atlas for travel",
        "What are the best cards for online shopping?",
        "I spend ₹50,000 monthly on groceries. Which card should I get?",
    ]
    
    print("💡 Example queries you can try:")
    for i, query in enumerate(example_queries, 1):
        print(f"   {i}. {query}")
    print()
    print("⚠️  Note: This demo uses MockLLM and empty knowledge base.")
    print("   For real queries, populate the knowledge base first.")
    print()
    print("Enter your query (or 'quit' to exit):")
    print("-" * 70)
    
    session_id = "demo_session_001"
    user_id = "demo_user"
    
    while True:
        try:
            # Get user input
            user_query = input("\n🔍 Your question: ").strip()
            
            if not user_query:
                continue
                
            if user_query.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Thank you for using the Credit Card Optimization System!")
                break
            
            print("\n⏳ Processing your query...")
            
            # Create a simple reasoning context
            # In production, this would come from conversation manager
            context = ReasoningContext(
                user_id=user_id,
                session_id=session_id,
                turn_number=1,
                original_query=user_query,
                query_intent=QueryIntent(
                    query_type=QueryType.TRANSACTION_OPTIMIZATION,
                    mentioned_card_ids=[],
                    transaction_category=None,
                    is_about_devaluation=False,
                    is_about_milestone=False,
                    is_comparison=False,
                ),
                user_profile=UserProfile(
                    user_id=user_id,
                    persona=Persona.BALANCED,
                    monthly_income_inr=100000.0,
                    total_credit_limit_inr=500000.0,
                    current_utilization=0.3,
                    payment_history_score=0.95,
                    liquidity_stress_score=0.0,
                ),
                candidate_card_ids=[],
            )
            
            # Process through orchestrator
            result = await orchestrator.process(context)
            
            # Display the response
            print("\n" + "=" * 70)
            print("📊 RESPONSE")
            print("=" * 70)
            print()
            print(f"Query Type: {result.query_type}")
            print(f"Success: {result.success}")
            print()
            
            if result.top_card_name:
                print("💳 Top Recommendation:")
                print(f"   Card: {result.top_card_name}")
                if result.top_card_utility_inr:
                    print(f"   Utility: ₹{result.top_card_utility_inr:.2f}")
                print()
                
                if result.alternative_cards:
                    print(f"📋 Alternatives: {len(result.alternative_cards)} cards")
                    print()
            else:
                print("ℹ️  No recommendations available (knowledge base is empty)")
                print()
            
            if result.explanation:
                print("📝 Explanation:")
                print(f"   {result.explanation[:200]}...")
                print()
            
            print("-" * 70)
            
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted. Exiting...")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("   Please try a different query.")
            import traceback
            traceback.print_exc()
            continue
    
    # Cleanup
    print(f"\n🧹 Cleaning up temporary files: {temp_dir}")
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)


async def quick_demo():
    """Run a quick demo with a predefined query."""
    
    print("=" * 70)
    print("Credit Card Optimization System - Quick Demo")
    print("=" * 70)
    print()
    
    # Initialize system
    orchestrator, conversation_manager, temp_dir = await initialize_system()
    
    # Example query
    query = "Which card should I use for dining at restaurants?"
    user_id = "demo_user"
    session_id = "quick_demo_001"
    
    print(f"📝 Query: {query}")
    print()
    print("⏳ Processing...")
    print()
    
    try:
        # Create reasoning context
        context = ReasoningContext(
            user_id=user_id,
            session_id=session_id,
            turn_number=1,
            original_query=query,
            query_intent=QueryIntent(
                query_type=QueryType.TRANSACTION_OPTIMIZATION,
                mentioned_card_ids=[],
                transaction_category="dining",
                is_about_devaluation=False,
                is_about_milestone=False,
                is_comparison=False,
            ),
            user_profile=UserProfile(
                user_id=user_id,
                persona=Persona.BALANCED,
                monthly_income_inr=100000.0,
                total_credit_limit_inr=500000.0,
                current_utilization=0.3,
                payment_history_score=0.95,
                liquidity_stress_score=0.0,
            ),
            candidate_card_ids=[],
        )
        
        # Process query
        result = await orchestrator.process(context)
        
        # Display response
        print("=" * 70)
        print("RESPONSE")
        print("=" * 70)
        print()
        print(f"Query Type: {result.query_type}")
        print(f"Success: {result.success}")
        print()
        
        if result.top_card_name:
            print("Top Recommendation:")
            print(f"  • {result.top_card_name}")
            if result.top_card_utility_inr:
                print(f"    Utility: ₹{result.top_card_utility_inr:.2f}")
            print()
            
            if result.alternative_cards:
                print(f"Alternatives: {len(result.alternative_cards)} other cards analyzed")
                print()
        else:
            print("ℹ️  No recommendations (knowledge base is empty)")
            print()
            print("To get real recommendations:")
            print("  1. Populate the knowledge base with card data")
            print("  2. Configure an LLM provider (Anthropic or Ollama)")
            print("  3. Run ingestion to process card information")
            print()
        
        if result.explanation:
            print("Explanation:")
            print(f"  {result.explanation}")
            print()
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    # Cleanup
    print(f"🧹 Cleaning up: {temp_dir}")
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)


def main():
    """Main entry point."""
    import sys
    
    print()
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        # Run quick demo
        asyncio.run(quick_demo())
    else:
        # Run interactive demo
        asyncio.run(demo_query_interactive())
    print()


if __name__ == "__main__":
    main()

# Made with Bob
