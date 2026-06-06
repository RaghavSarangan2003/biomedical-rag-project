"""
ingest.py — Load biomedical abstracts into a ChromaDB vector store.

WHY THIS EXISTS:
RAG systems need to search documents by semantic meaning, not keyword matching.
To do that, we convert each abstract into a dense vector (embedding) that captures
its meaning. ChromaDB stores these vectors and handles similarity search for us.

This script only needs to run once. After that, the vector store persists on disk
and the retrieval step queries it directly.
"""

import json
import os
import chromadb
from chromadb.utils import embedding_functions

# --- Constants ---
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "abstracts.json")
CHROMA_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
COLLECTION_NAME = "biomedical_abstracts"

# WHY sentence-transformers/all-MiniLM-L6-v2?
# It's a lightweight model (80MB) that produces high-quality sentence embeddings.
# It runs entirely locally — no API key needed — and is fast enough on CPU.
# The 'L6' means 6 transformer layers; small but accurate enough for retrieval tasks.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_abstracts(path: str) -> list[dict]:
    """Load abstracts from JSON file."""
    with open(path, "r") as f:
        abstracts = json.load(f)
    print(f"Loaded {len(abstracts)} abstracts from {path}")
    return abstracts


def build_document_text(abstract: dict) -> str:
    """
    Combine title + abstract into a single string for embedding.

    WHY: Embedding the title alongside the abstract improves retrieval because
    titles often contain the key terms a user query will match against.
    In production you might also include keywords, MeSH terms, or author info.
    """
    return f"{abstract['title']}. {abstract['abstract']}"


def ingest(abstracts: list[dict], chroma_path: str, collection_name: str) -> None:
    """
    Embed each abstract and store it in ChromaDB.

    ChromaDB stores three things per document:
    - The embedding vector (for similarity search)
    - The raw document text (returned with results)
    - Metadata (source, year, id — for filtering and display)
    """
    # Persistent client stores the vector database to disk
    # so we don't re-embed every time the programme runs
    client = chromadb.PersistentClient(path=chroma_path)

    # Embedding function wraps the sentence-transformers model
    # ChromaDB calls this automatically when adding or querying documents
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )

    # Delete existing collection if re-ingesting (clean slate)
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(collection_name)
        print(f"Deleted existing collection '{collection_name}' for fresh ingest.")

    collection = client.create_collection(
        name=collection_name,
        embedding_function=ef,
        # cosine similarity is standard for semantic search with normalised embeddings
        metadata={"hnsw:space": "cosine"}
    )

    # Prepare data in the format ChromaDB expects
    ids = [a["id"] for a in abstracts]
    documents = [build_document_text(a) for a in abstracts]
    metadatas = [
        {
            "title": a["title"],
            "source": a["source"],
            "year": a["year"]
        }
        for a in abstracts
    ]

    # Add all documents in one batch
    # ChromaDB calls the embedding function on each document here
    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )

    print(f"Ingested {len(abstracts)} abstracts into collection '{collection_name}'.")
    print(f"Vector store saved to: {chroma_path}")


def main():
    abstracts = load_abstracts(DATA_PATH)
    ingest(abstracts, CHROMA_DB_PATH, COLLECTION_NAME)
    print("\nDone. Run main.py to query the system.")


if __name__ == "__main__":
    main()
