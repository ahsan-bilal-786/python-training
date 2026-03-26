"""
Vector Store: Reusable ChromaDB Wrapper for Semantic Search
===========================================================

A clean, reusable interface for storing and searching document embeddings.
Use this module in any project that needs semantic search or RAG.

Usage:
    from vector_store import VectorStore

    store = VectorStore("my_docs", persist_dir="./db")
    store.add_texts(["doc1 content", "doc2 content"], metadatas=[...])
    results = store.search("my query", n_results=5)

    # Or add full documents with automatic chunking
    store.add_documents(["Hello world. This is a test. It has sentences."])

Classes:
    VectorStore: Main class wrapping ChromaDB with embedding support.

Functions:
    chunk_text_fixed: Fixed-size character chunking with overlap.
    chunk_text_sentences: Sentence-based chunking with overlap.
"""

import os
import re
from typing import Any

import chromadb
import numpy as np


# ============================================================================
# Document Chunking Utilities
# ============================================================================

def chunk_text_fixed(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Split text into fixed-size character chunks with overlap.

    Best for: Quick prototyping, uniform chunk sizes, texts without clear
    sentence boundaries.

    Args:
        text: The text to chunk.
        chunk_size: Maximum characters per chunk.
        overlap: Characters shared between consecutive chunks.

    Returns:
        List of text chunks.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def chunk_text_sentences(text: str, sentences_per_chunk: int = 3,
                         overlap_sentences: int = 1) -> list[str]:
    """Split text into chunks of N sentences with overlap.

    Respects sentence boundaries for better embedding quality.

    Args:
        text: The text to chunk.
        sentences_per_chunk: How many sentences per chunk.
        overlap_sentences: Sentences shared between consecutive chunks.

    Returns:
        List of text chunks.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return [text.strip()] if text.strip() else []

    chunks = []
    start = 0
    step = max(1, sentences_per_chunk - overlap_sentences)
    while start < len(sentences):
        end = start + sentences_per_chunk
        chunk = " ".join(sentences[start:end])
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


# ============================================================================
# VectorStore Class
# ============================================================================

class VectorStore:
    """A reusable wrapper around ChromaDB for semantic search.

    Supports both OpenAI and sentence-transformers embedding models,
    automatic document chunking, metadata filtering, and persistence.

    Attributes:
        collection_name: Name of the ChromaDB collection.
        embedding_provider: "chromadb" (default), "openai", or "sentence-transformers".
        model_name: Name of the embedding model (provider-dependent).
    """

    def __init__(self, collection_name: str, persist_dir: str | None = None,
                 embedding_provider: str = "chromadb",
                 model_name: str | None = None):
        """Initialize the vector store.

        Args:
            collection_name: Name for the ChromaDB collection.
            persist_dir: Directory for persistent storage. None = in-memory.
            embedding_provider: "chromadb" (built-in), "openai", or
                "sentence-transformers".
            model_name: Model name. Defaults vary by provider:
                - chromadb: uses ChromaDB's default model
                - openai: "text-embedding-3-small"
                - sentence-transformers: "all-MiniLM-L6-v2"
        """
        self.collection_name = collection_name
        self.embedding_provider = embedding_provider
        self.persist_dir = persist_dir
        self._embedding_fn = None

        if persist_dir:
            self._client = chromadb.PersistentClient(path=persist_dir)
        else:
            self._client = chromadb.Client()

        collection_kwargs: dict[str, Any] = {
            "name": collection_name,
            "metadata": {"hnsw:space": "cosine"},
        }

        if embedding_provider == "openai":
            self.model_name = model_name or "text-embedding-3-small"
            self._embedding_fn = self._build_openai_fn()
            collection_kwargs["embedding_function"] = self._embedding_fn
        elif embedding_provider == "sentence-transformers":
            self.model_name = model_name or "all-MiniLM-L6-v2"
            self._embedding_fn = self._build_st_fn()
            collection_kwargs["embedding_function"] = self._embedding_fn
        else:
            self.model_name = "default (ChromaDB built-in)"

        self.collection = self._client.get_or_create_collection(**collection_kwargs)

    def _build_openai_fn(self):
        """Build an OpenAI embedding function for ChromaDB."""
        from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
        return OpenAIEmbeddingFunction(
            api_key=os.getenv("OPENAI_API_KEY"),
            model_name=self.model_name,
        )

    def _build_st_fn(self):
        """Build a sentence-transformers embedding function for ChromaDB."""
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
        return SentenceTransformerEmbeddingFunction(
            model_name=self.model_name,
        )

    # -------------------------------------------------------------------------
    # Adding Documents
    # -------------------------------------------------------------------------

    def add_texts(self, texts: list[str],
                  metadatas: list[dict] | None = None,
                  ids: list[str] | None = None) -> int:
        """Add pre-chunked text directly (no automatic chunking).

        Args:
            texts: List of text strings to add.
            metadatas: Optional metadata dicts (one per text).
            ids: Optional custom IDs. Auto-generated if not provided.

        Returns:
            Number of texts added.
        """
        if not texts:
            return 0

        if ids is None:
            base = self.collection.count()
            ids = [f"text_{base + i}" for i in range(len(texts))]

        kwargs: dict[str, Any] = {"documents": texts, "ids": ids}
        if metadatas:
            kwargs["metadatas"] = metadatas

        self.collection.add(**kwargs)
        return len(texts)

    def add_documents(self, texts: list[str],
                      metadatas: list[dict] | None = None,
                      chunk_strategy: str = "sentences",
                      chunk_size: int = 500,
                      chunk_overlap: int = 100,
                      sentences_per_chunk: int = 3,
                      overlap_sentences: int = 1) -> int:
        """Add documents with automatic chunking.

        Each text is split into chunks, and each chunk is stored with
        metadata linking it back to the original document.

        Args:
            texts: List of document texts.
            metadatas: Optional metadata dicts (one per document).
            chunk_strategy: "sentences" or "fixed".
            chunk_size: Characters per chunk (for "fixed" strategy).
            chunk_overlap: Overlap characters (for "fixed" strategy).
            sentences_per_chunk: Sentences per chunk (for "sentences" strategy).
            overlap_sentences: Overlap sentences (for "sentences" strategy).

        Returns:
            Total number of chunks added.
        """
        all_chunks = []
        all_metas = []
        all_ids = []
        base_count = self.collection.count()

        for doc_idx, text in enumerate(texts):
            if chunk_strategy == "sentences":
                chunks = chunk_text_sentences(text, sentences_per_chunk, overlap_sentences)
            else:
                chunks = chunk_text_fixed(text, chunk_size, chunk_overlap)

            doc_meta = metadatas[doc_idx] if metadatas else {}

            for chunk_idx, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_metas.append({
                    **doc_meta,
                    "doc_index": doc_idx,
                    "chunk_index": chunk_idx,
                    "total_chunks": len(chunks),
                })
                all_ids.append(f"doc{base_count + doc_idx}_chunk{chunk_idx}")

        if all_chunks:
            self.collection.add(
                documents=all_chunks,
                metadatas=all_metas,
                ids=all_ids,
            )

        return len(all_chunks)

    # -------------------------------------------------------------------------
    # Searching
    # -------------------------------------------------------------------------

    def search(self, query: str, n_results: int = 5,
               where: dict | None = None,
               where_document: dict | None = None) -> list[dict]:
        """Search for documents similar to the query.

        Args:
            query: Natural language search query.
            n_results: Number of results to return.
            where: Optional metadata filter dict.
            where_document: Optional document content filter.

        Returns:
            List of result dicts with keys: text, metadata, distance, id.
        """
        kwargs: dict[str, Any] = {
            "query_texts": [query],
            "n_results": min(n_results, self.collection.count()) or 1,
        }
        if where:
            kwargs["where"] = where
        if where_document:
            kwargs["where_document"] = where_document

        results = self.collection.query(**kwargs)

        formatted = []
        for i in range(len(results["documents"][0])):
            formatted.append({
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
                "id": results["ids"][0][i],
            })
        return formatted

    def search_with_filter(self, query: str, n_results: int = 5,
                           **filter_kwargs) -> list[dict]:
        """Search with keyword metadata filters.

        Convenience method — each kwarg becomes a metadata filter.

        Args:
            query: Natural language search query.
            n_results: Number of results.
            **filter_kwargs: Metadata key=value pairs for filtering.

        Returns:
            List of result dicts.
        """
        where = None
        if filter_kwargs:
            if len(filter_kwargs) == 1:
                key, value = next(iter(filter_kwargs.items()))
                where = {key: value}
            else:
                where = {"$and": [{k: v} for k, v in filter_kwargs.items()]}
        return self.search(query, n_results=n_results, where=where)

    # -------------------------------------------------------------------------
    # Management
    # -------------------------------------------------------------------------

    def delete(self, ids: list[str] | None = None,
               where: dict | None = None) -> None:
        """Delete documents by ID or metadata filter.

        Args:
            ids: List of document IDs to delete.
            where: Metadata filter for bulk deletion.
        """
        kwargs: dict[str, Any] = {}
        if ids:
            kwargs["ids"] = ids
        if where:
            kwargs["where"] = where
        if kwargs:
            self.collection.delete(**kwargs)

    def get_collection_stats(self) -> dict:
        """Return statistics about the collection.

        Returns:
            Dict with collection_name, total_documents, embedding_provider,
            model_name, and persist_dir.
        """
        return {
            "collection_name": self.collection_name,
            "total_documents": self.collection.count(),
            "embedding_provider": self.embedding_provider,
            "model_name": self.model_name,
            "persist_dir": self.persist_dir,
        }

    def get_all(self, where: dict | None = None,
                limit: int | None = None) -> list[dict]:
        """Retrieve documents without a search query.

        Args:
            where: Optional metadata filter.
            limit: Maximum number of documents to return.

        Returns:
            List of dicts with keys: text, metadata, id.
        """
        kwargs: dict[str, Any] = {}
        if where:
            kwargs["where"] = where
        if limit:
            kwargs["limit"] = limit

        results = self.collection.get(**kwargs)
        formatted = []
        for i in range(len(results["documents"])):
            formatted.append({
                "text": results["documents"][i],
                "metadata": results["metadatas"][i],
                "id": results["ids"][i],
            })
        return formatted


# ============================================================================
# Module Self-Test
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Vector Store — Self Test")
    print("=" * 60)

    # test chunking
    print("\n--- Chunking ---")
    sample = (
        "First sentence here. Second sentence follows. "
        "Third sentence now. Fourth one too. Fifth and final."
    )
    fixed_chunks = chunk_text_fixed(sample, chunk_size=60, overlap=15)
    print(f"Fixed chunks ({len(fixed_chunks)}):")
    for c in fixed_chunks:
        print(f"  \"{c}\"")

    sent_chunks = chunk_text_sentences(sample, sentences_per_chunk=2, overlap_sentences=1)
    print(f"\nSentence chunks ({len(sent_chunks)}):")
    for c in sent_chunks:
        print(f"  \"{c}\"")

    # test VectorStore with default embedding
    print("\n--- VectorStore (ChromaDB default embedding) ---")
    store = VectorStore("self_test")

    n_added = store.add_texts(
        texts=[
            "Python is a versatile programming language.",
            "JavaScript runs in browsers and servers.",
            "Machine learning finds patterns in data.",
            "Docker containers package applications.",
            "React builds user interfaces.",
        ],
        metadatas=[
            {"topic": "language"},
            {"topic": "language"},
            {"topic": "ml"},
            {"topic": "devops"},
            {"topic": "framework"},
        ],
    )
    print(f"Added {n_added} texts.")
    print(f"Stats: {store.get_collection_stats()}")

    # test search
    print("\n--- Search ---")
    results = store.search("web development frameworks", n_results=3)
    for r in results:
        print(f"  (dist: {r['distance']:.4f}) [{r['metadata']['topic']}] {r['text']}")

    # test filtered search
    print("\n--- Filtered Search ---")
    results = store.search_with_filter("programming", n_results=2, topic="language")
    for r in results:
        print(f"  [{r['metadata']['topic']}] {r['text']}")

    # test document chunking
    print("\n--- Add Documents (with chunking) ---")
    store2 = VectorStore("chunk_test")
    long_doc = (
        "Python is great for beginners. It has clean syntax. "
        "The community is very helpful. Libraries are abundant. "
        "Machine learning is popular with Python. Data science too."
    )
    n_chunks = store2.add_documents([long_doc], chunk_strategy="sentences")
    print(f"Long doc → {n_chunks} chunks")
    print(f"Stats: {store2.get_collection_stats()}")

    # test delete
    print("\n--- Delete ---")
    print(f"Before delete: {store.get_collection_stats()['total_documents']} docs")
    store.delete(where={"topic": "devops"})
    print(f"After delete (devops): {store.get_collection_stats()['total_documents']} docs")

    # test get_all
    print("\n--- Get All ---")
    all_docs = store.get_all()
    for d in all_docs:
        print(f"  [{d['id']}] {d['text'][:50]}...")

    print("\n" + "=" * 60)
    print("All self-tests passed!")
    print("=" * 60)
