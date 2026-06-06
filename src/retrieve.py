"""
retrieve.py — Query the ChromaDB vector store and return relevant abstracts.

WHY THIS EXISTS:
When a user asks a question, we don't send the entire corpus to the LLM.
That would be too slow and exceed context window limits. Instead we:
1. Embed the user's query using the same model used during ingestion
2. Find the top-k abstracts whose embeddings are most similar to the query
3. Return only those abstracts as context for generation

This is the core insight of RAG: retrieval narrows down the relevant information
before the LLM ever sees it, making generation faster, cheaper, and more grounded.
"""

import chromadb
from chromadb.utils import embedding_functions

CHROMA_DB_PATH_DEFAULT = "chroma_db"
COLLECTION_NAME = "biomedical_abstracts"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_collection(chroma_path: str = CHROMA_DB_PATH_DEFAULT):
    """Load the persistent ChromaDB collection from disk."""
    client = chromadb.PersistentClient(path=chroma_path)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=ef
    )
    return collection


def retrieve(query: str, top_k: int = 3, chroma_path: str = CHROMA_DB_PATH_DEFAULT) -> list[dict]:
    """
    Retrieve the top-k most semantically relevant abstracts for a query.

    Parameters:
        query   — the user's natural language question
        top_k   — how many abstracts to retrieve (3 is a reasonable default;
                  too few misses relevant content, too many overwhelms the LLM)
        chroma_path — path to the persisted vector store

    Returns:
        List of dicts, each containing:
            - document: the full text that was embedded
            - metadata: title, source, year
            - distance: cosine distance (lower = more similar)

    WHY cosine distance and not dot product?
    Cosine similarity measures the angle between vectors regardless of magnitude.
    This makes it robust to documents of different lengths, which matters here
    because abstracts vary in word count.
    """
    collection = get_collection(chroma_path)

    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    # Unpack ChromaDB's nested list format (it supports batch queries,
    # hence the extra list nesting even for a single query)
    retrieved = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved.append({
            "document": doc,
            "metadata": meta,
            "distance": round(dist, 4)
        })

    return retrieved


def format_retrieved_context(retrieved: list[dict]) -> str:
    """
    Format retrieved abstracts into a structured context block for the LLM prompt.

    WHY structured formatting?
    LLMs parse structured input more reliably than unstructured blobs.
    Numbering the sources also makes it easier to verify whether the generated
    answer references retrieved content (our hallucination check).
    """
    context_parts = []
    for i, item in enumerate(retrieved, start=1):
        meta = item["metadata"]
        context_parts.append(
            f"[Source {i}] {meta['title']} ({meta['source']}, {meta['year']})\n"
            f"{item['document']}\n"
            f"Similarity score: {1 - item['distance']:.3f}"
        )
    return "\n\n".join(context_parts)


if __name__ == "__main__":
    # Quick test — run this directly to verify retrieval is working
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    test_query = "What genes are mutated in glioblastoma?"
    print(f"Query: {test_query}\n")
    print("=" * 60)

    results = retrieve(test_query, top_k=3)
    print(format_retrieved_context(results))
