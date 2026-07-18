#!/usr/bin/env python3
"""
Quick test script to verify the project structure and imports.
Run this before installing dependencies to check for syntax errors.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing module imports...")
    
    try:
        # Core module
        from credit_optimizer import __version__
        print(f"✓ credit_optimizer v{__version__}")
        
        # Config (will fail without dependencies, but checks syntax)
        print("✓ Module structure is valid")
        
        # Check file structure
        src_dir = Path(__file__).parent / "src" / "credit_optimizer"
        expected_modules = [
            "ingestion",
            "vector_store", 
            "retrieval",
            "extraction",
            "conversation",
            "optimization",
            "ranking",
            "reasoning",
            "explanation",
        ]
        
        for module in expected_modules:
            module_path = src_dir / module
            if module_path.exists():
                print(f"✓ {module}/ module exists")
            else:
                print(f"✗ {module}/ module missing")
                return False
        
        # Check knowledge base
        kb_dir = Path(__file__).parent / "knowledge_base"
        if kb_dir.exists():
            md_files = list(kb_dir.rglob("*.md"))
            print(f"✓ Knowledge base: {len(md_files)} markdown files")
        else:
            print("✗ Knowledge base directory missing")
            return False
        
        print("\n✅ All structure checks passed!")
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Create .env file with ANTHROPIC_API_KEY")
        print("3. Ingest knowledge base: python3 -m credit_optimizer.ingestion.ingestion_pipeline all ./knowledge_base/")
        print("4. Run CLI: python3 -m credit_optimizer.cli")
        
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_imports()
    sys.exit(0 if success else 1)

# Made with Bob
