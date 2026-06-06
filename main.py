"""
main.py — CLI entrypoint for the Biomedical RAG system.

Usage:
    python main.py                         # interactive mode
    python main.py --query "your question" # single query mode
    python main.py --ingest                # re-ingest the corpus

Pipeline:
    User query → embed query → retrieve top-k abstracts →
    build prompt with context → generate answer → hallucination check → display
"""

import argparse
import os
import sys

# Add src to path so imports work regardless of where script is run from
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.retrieve import retrieve, format_retrieved_context
from src.generate import build_prompt, generate_answer, hallucination_check

CHROMA_DB_PATH = os.path.join(os.path.dirname(__file__), "chroma_db")
TOP_K = 3


def run_query(query: str, verbose: bool = False) -> None:
    """Execute the full RAG pipeline for a single query."""

    print(f"\n{'='*65}")
    print(f"  QUERY: {query}")
    print(f"{'='*65}")

    # --- STEP 1: RETRIEVAL ---
    print(f"\n[1/3] Retrieving top {TOP_K} relevant abstracts...")
    retrieved = retrieve(query, top_k=TOP_K, chroma_path=CHROMA_DB_PATH)

    if not retrieved:
        print("No results found in the vector store. Run with --ingest first.")
        return

    # Always show what was retrieved — this is a key part of RAG transparency
    print("\n  Retrieved sources:")
    for i, item in enumerate(retrieved, 1):
        meta = item["metadata"]
        similarity = 1 - item["distance"]
        print(f"  [{i}] {meta['title'][:70]}...")
        print(f"       {meta['source']}, {meta['year']} | similarity: {similarity:.3f}")

    if verbose:
        print("\n--- Full retrieved context ---")
        print(format_retrieved_context(retrieved))

    # --- STEP 2: GENERATION ---
    print("\n[2/3] Generating answer...")
    context = format_retrieved_context(retrieved)
    prompt = build_prompt(query, context)
    answer = generate_answer(prompt)

    print(f"\n  ANSWER:\n  {answer}")

    # --- STEP 3: HALLUCINATION CHECK ---
    print("\n[3/3] Running hallucination check...")
    check = hallucination_check(answer, retrieved)

    print(f"\n  Grounding score : {check['grounding_score']:.1%}")
    print(f"  Verdict         : {check['verdict']}")
    if check.get("unverified_terms"):
        print(f"  Unverified terms: {', '.join(check['unverified_terms'])}")

    print(f"\n{'='*65}\n")


def interactive_mode() -> None:
    """Run an interactive query loop."""
    print("\n" + "="*65)
    print("  Biomedical RAG System — Oncology Target Knowledge Base")
    print("  Type 'quit' or 'exit' to stop.")
    print("  Type 'verbose' before a query to see full retrieved context.")
    print("="*65)

    example_queries = [
        "What genes are mutated in glioblastoma?",
        "How do PARP inhibitors work in BRCA-mutated cancers?",
        "What is the role of PD-L1 in tumour immune evasion?",
        "Why has KRAS been difficult to target?",
        "How does AI help with cancer target identification?",
    ]
    print("\n  Example queries:")
    for q in example_queries:
        print(f"    • {q}")
    print()

    while True:
        try:
            user_input = input("Query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Goodbye.")
            break

        verbose = False
        if user_input.lower().startswith("verbose "):
            verbose = True
            user_input = user_input[8:].strip()

        run_query(user_input, verbose=verbose)


def ingest_corpus() -> None:
    """Ingest (or re-ingest) the abstract corpus into ChromaDB."""
    from ingest import load_abstracts, ingest, DATA_PATH, COLLECTION_NAME
    abstracts = load_abstracts(DATA_PATH)
    ingest(abstracts, CHROMA_DB_PATH, COLLECTION_NAME)


def check_ingested() -> bool:
    """Check whether the vector store already exists."""
    return os.path.exists(CHROMA_DB_PATH) and os.listdir(CHROMA_DB_PATH)


def main():
    parser = argparse.ArgumentParser(
        description="Biomedical RAG system for oncology target knowledge retrieval."
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        help="Run a single query and exit."
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Ingest (or re-ingest) the abstract corpus into ChromaDB."
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show full retrieved context in output."
    )
    args = parser.parse_args()

    # Always ingest first if the vector store doesn't exist
    if not check_ingested() and not args.ingest:
        print("Vector store not found. Running ingest first...")
        ingest_corpus()

    if args.ingest:
        ingest_corpus()
        return

    if args.query:
        run_query(args.query, verbose=args.verbose)
    else:
        interactive_mode()


if __name__ == "__main__":
    main()
