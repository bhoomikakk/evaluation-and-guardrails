"""Simple vector retrieval over the local ChromaDB scikit-learn corpus.

Run directly to test retrieval:
    python -m src.retrieve "How do I prevent data leakage when scaling?"
"""

from __future__ import annotations

import sys

import chromadb
from sentence_transformers import SentenceTransformer

from config.settings import settings
from src.schemas import RetrievedChunk

_EMBEDDER: SentenceTransformer | None = None
_COLLECTION = None


def _get_embedder() -> SentenceTransformer:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer(settings.embedding_model)
    return _EMBEDDER


def _get_collection():
    global _COLLECTION
    if _COLLECTION is None:
        client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        _COLLECTION = client.get_collection(settings.chroma_collection)
    return _COLLECTION


def retrieve(question: str, top_k: int | None = None) -> list[RetrievedChunk]:
    """Return the top-k most similar chunks with cosine similarity scores."""
    k = top_k or settings.top_k
    embedder = _get_embedder()
    collection = _get_collection()

    query_embedding = embedder.encode([question], normalize_embeddings=True).tolist()
    result = collection.query(
        query_embeddings=query_embedding,
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    ids = result["ids"][0]
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    distances = result["distances"][0]

    chunks: list[RetrievedChunk] = []
    for chunk_id, doc, meta, dist in zip(ids, docs, metas, distances):
        # ChromaDB cosine distance is (1 - cosine_similarity)
        similarity = round(1.0 - float(dist), 4)
        chunks.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                source_file=str(meta.get("source_file", "")),
                section=str(meta.get("section", "")),
                text=doc,
                score=similarity,
            )
        )
    return chunks


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() or "How do I avoid data leakage with StandardScaler?"
    hits = retrieve(query)
    print(f"Query: {query}\n")
    for rank, h in enumerate(hits, start=1):
        preview = h.text.replace("\n", " ")[:180]
        print(f"{rank}. [{h.chunk_id}] score={h.score:.4f} | {h.source_file} > {h.section}")
        print(f"   {preview}...\n")


if __name__ == "__main__":
    main()
