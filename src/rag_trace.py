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
