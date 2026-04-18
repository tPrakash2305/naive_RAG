"""
main.py
=======
Orchestrates the complete Naive RAG pipeline:
  1. Load data
  2. Build RAG pipeline
  3. Run evaluation
  4. Generate visualizations
  5. Demo sample queries
"""

import json
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    from data_loader import load_dataset_with_fallback, extract_texts_and_qa
    from rag_pipeline import build_chunk_corpus, NaiveRAGPipeline
    from evaluation import run_evaluation, aggregate_metrics, print_evaluation_table
    from visualize import generate_all_plots

    print("\n" + "=" * 70)
    print("   NAIVE RAG PIPELINE — INSURANCE POLICY QA SYSTEM")
    print("=" * 70 + "\n")

    # ── 1. Data ──────────────────────────────────────────────
    logger.info("STEP 1: Loading data …")
    docs = load_dataset_with_fallback()
    texts, qa_pairs = extract_texts_and_qa(docs)

    # ── 2. Chunking ──────────────────────────────────────────
    logger.info("STEP 2: Chunking documents …")
    corpus = build_chunk_corpus(texts, chunk_size=120, overlap=20)

    # ── 3. RAG pipeline ──────────────────────────────────────
    logger.info("STEP 3: Building RAG pipeline (embedding + FAISS) …")
    pipeline = NaiveRAGPipeline(corpus, top_k=4)

    # ── 4. Demo queries ──────────────────────────────────────
    demo_queries = [
        "What is the waiting period for pre-existing diseases in health insurance?",
        "What are the exclusions in motor vehicle insurance?",
        "How does the no-claim bonus work?",
        "What documents are needed for a claim?",
        "Is earthquake covered in home insurance?",
    ]

    print("\n" + "─" * 70)
    print("DEMO QUERIES")
    print("─" * 70)
    for q in demo_queries:
        print(f"\n❓ QUERY  : {q}")
        result = pipeline.answer(q)
        print(f"📄 ANSWER : {result['answer'][:300]}")
        print(f"🔗 TOP CHUNK [{result['retrieved_chunks'][0]['similarity_score']:.4f}]: "
              f"{result['retrieved_chunks'][0]['chunk_id']}")
        print(f"⏱  LATENCY: {result['latency_s']}s")
        print("   Retrieved chunks:")
        for c in result["retrieved_chunks"]:
            print(f"   [{c['similarity_score']:.4f}] {c['chunk_id']} | {c['text'][:80]}…")

    # ── 5. Evaluation ─────────────────────────────────────────
    logger.info("\nSTEP 4: Running full evaluation …")
    records = run_evaluation(pipeline, qa_pairs)
    agg = print_evaluation_table(records)

    print("\n📊 AGGREGATE METRICS SUMMARY")
    print("-" * 40)
    for k, v in agg.items():
        bar = "█" * int(v * 20) + "░" * (20 - int(v * 20))
        print(f"  {k:<22} {bar}  {v:.4f}")

    # ── 6. Save results ───────────────────────────────────────
    output_path = os.path.join(os.path.dirname(__file__), "eval_results.json")
    with open(output_path, "w") as f:
        json.dump({"records": records, "aggregate": agg}, f, indent=2)
    logger.info(f"Evaluation results saved to {output_path}")

    # ── 7. Visualizations ─────────────────────────────────────
    logger.info("\nSTEP 5: Generating visualizations …")
    plot_paths = generate_all_plots(records, agg)
    print(f"\n📈 Plots saved:")
    for p in plot_paths:
        print(f"   {p}")

    print("\n" + "=" * 70)
    print("✅ Pipeline complete!")
    print("=" * 70 + "\n")

    return pipeline, records, agg


if __name__ == "__main__":
    main()
