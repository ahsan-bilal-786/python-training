"""
RAG Pipeline: Production-Ready Retrieval-Augmented Generation
=============================================================

A complete RAG implementation with configurable components for document
loading, chunking, vector storage, retrieval, and LLM generation.

Designed for reuse in Module 10's FastAPI app and any project that needs
"chat with your documents" functionality.

Usage:
    from rag_pipeline import RAGPipeline

    rag = RAGPipeline(collection_name="my_docs")
    rag.ingest_files(["docs/guide.md", "docs/faq.md"])
    result = rag.query("What is the refund policy?")
    print(result["answer"])
    print(result["sources"])

Classes:
    RAGPipeline: Main class wrapping the full RAG workflow.

Functions:
    chunk_text: Split text into chunks using various strategies.
    load_file: Load a document from a file path.
"""

import os
import re
import json
import hashlib
from typing import Any

import chromadb
from openai import OpenAI


# ============================================================================
# Document Loading
# ============================================================================

def load_file(filepath: str) -> dict:
    """Load a document from a file path and return content with metadata.

    Supports: .txt, .md, .pdf (requires pypdf).

    Args:
        filepath: Path to the file.

    Returns:
        Dict with keys: content, source, type, size.
    """
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(filepath)
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text and text.strip():
                pages.append(text.strip())
        content = "\n\n".join(pages)
    else:
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

    return {
        "content": content,
        "source": os.path.basename(filepath),
        "type": ext,
        "size": len(content),
    }


# ============================================================================
# Text Chunking
# ============================================================================

def chunk_text(text: str, strategy: str = "recursive",
               chunk_size: int = 500, overlap: int = 100,
               sentences_per_chunk: int = 3,
               overlap_sentences: int = 1) -> list[str]:
    """Split text into chunks using the specified strategy.

    Args:
        text: The text to chunk.
        strategy: "fixed", "recursive", or "sentences".
        chunk_size: Max characters per chunk (fixed/recursive).
        overlap: Character overlap between chunks (fixed/recursive).
        sentences_per_chunk: Sentences per chunk (sentences strategy).
        overlap_sentences: Sentence overlap (sentences strategy).

    Returns:
        List of text chunks.
    """
    if strategy == "fixed":
        return _chunk_fixed(text, chunk_size, overlap)
    elif strategy == "sentences":
        return _chunk_sentences(text, sentences_per_chunk, overlap_sentences)
    else:
        return _chunk_recursive(text, chunk_size, overlap)


def _chunk_fixed(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Fixed-size character chunking with overlap."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def _chunk_sentences(text: str, sentences_per_chunk: int,
                     overlap_sentences: int) -> list[str]:
    """Sentence-based chunking with overlap."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return [text.strip()] if text.strip() else []

    chunks = []
    step = max(1, sentences_per_chunk - overlap_sentences)
    for start in range(0, len(sentences), step):
        end = start + sentences_per_chunk
        chunk = " ".join(sentences[start:end])
        if chunk:
            chunks.append(chunk)
        if end >= len(sentences):
            break
    return chunks


def _chunk_recursive(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Recursive character splitting on paragraph/line/sentence boundaries."""
    separators = ["\n\n", "\n", ". ", " "]

    def _split(text_part, seps):
        if len(text_part) <= chunk_size:
            return [text_part.strip()] if text_part.strip() else []
        sep = seps[0]
        rest = seps[1:] if len(seps) > 1 else seps
        parts = text_part.split(sep)
        chunks = []
        current = ""
        for part in parts:
            candidate = current + sep + part if current else part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current.strip():
                    chunks.append(current.strip())
                if len(part) > chunk_size and len(rest) > 0:
                    chunks.extend(_split(part, rest))
                    current = ""
                else:
                    current = part
        if current.strip():
            chunks.append(current.strip())
        return chunks

    raw = _split(text, separators)
    if overlap == 0 or len(raw) <= 1:
        return raw

    overlapped = [raw[0]]
    for i in range(1, len(raw)):
        prev_tail = raw[i - 1][-overlap:]
        overlapped.append(prev_tail + " " + raw[i])
    return overlapped


# ============================================================================
# RAG Pipeline
# ============================================================================

class RAGPipeline:
    """Production-ready Retrieval-Augmented Generation pipeline.

    Supports:
        - Multiple document formats (text, markdown, PDF)
        - Configurable chunking strategies
        - ChromaDB vector storage with cosine similarity
        - Query with source tracking
        - Conversation history for follow-up questions
        - Multi-query retrieval for better recall
        - LLM-based reranking for better precision

    Attributes:
        collection_name: Name of the ChromaDB collection.
        model: LLM model for answer generation.
        chunk_strategy: Default chunking strategy.
        chunk_size: Default chunk size in characters.
        chunk_overlap: Default overlap in characters.
    """

    def __init__(self, collection_name: str = "rag_pipeline",
                 persist_dir: str | None = None,
                 model: str = "gpt-4o-mini",
                 chunk_strategy: str = "recursive",
                 chunk_size: int = 500,
                 chunk_overlap: int = 100,
                 system_prompt: str | None = None):
        """Initialize the RAG pipeline.

        Args:
            collection_name: Name for the ChromaDB collection.
            persist_dir: Directory for persistent storage. None = in-memory.
            model: OpenAI model for generation.
            chunk_strategy: "fixed", "recursive", or "sentences".
            chunk_size: Max characters per chunk.
            chunk_overlap: Character overlap between chunks.
            system_prompt: Custom system prompt for the LLM.
        """
        self.collection_name = collection_name
        self.model = model
        self.chunk_strategy = chunk_strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.conversation_history: list[dict] = []

        self.system_prompt = system_prompt or (
            "You are a helpful assistant that answers questions based on "
            "provided context. Be concise and always cite your sources. "
            "If the context doesn't contain enough information, say so."
        )

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        self._llm = OpenAI(api_key=api_key)

        if persist_dir:
            self._chroma = chromadb.PersistentClient(path=persist_dir)
        else:
            self._chroma = chromadb.Client()

        self.collection = self._chroma.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        self._doc_count = 0

    # -------------------------------------------------------------------------
    # Document Ingestion
    # -------------------------------------------------------------------------

    def ingest_text(self, text: str, source: str = "unknown",
                    metadata: dict | None = None,
                    chunk_strategy: str | None = None,
                    chunk_size: int | None = None,
                    chunk_overlap: int | None = None) -> int:
        """Chunk and store a text document.

        Args:
            text: The document text.
            source: Source identifier for this document.
            metadata: Additional metadata to attach to each chunk.
            chunk_strategy: Override default chunking strategy.
            chunk_size: Override default chunk size.
            chunk_overlap: Override default overlap.

        Returns:
            Number of chunks created.
        """
        strategy = chunk_strategy or self.chunk_strategy
        size = chunk_size or self.chunk_size
        overlap = chunk_overlap or self.chunk_overlap

        chunks = chunk_text(text, strategy=strategy,
                            chunk_size=size, overlap=overlap)

        if not chunks:
            return 0

        base_meta = metadata or {}
        ids = []
        metas = []
        for i, chunk in enumerate(chunks):
            chunk_hash = hashlib.md5(chunk.encode()).hexdigest()[:8]
            ids.append(f"{source}_{chunk_hash}_{i}")
            metas.append({
                **base_meta,
                "source": source,
                "chunk_index": i,
                "total_chunks": len(chunks),
            })

        self.collection.add(documents=chunks, ids=ids, metadatas=metas)
        self._doc_count += 1
        return len(chunks)

    def ingest_file(self, filepath: str,
                    metadata: dict | None = None) -> int:
        """Load and ingest a file.

        Args:
            filepath: Path to the file.
            metadata: Additional metadata.

        Returns:
            Number of chunks created.
        """
        doc = load_file(filepath)
        file_meta = {"type": doc["type"], "file_size": doc["size"]}
        if metadata:
            file_meta.update(metadata)
        return self.ingest_text(
            doc["content"], source=doc["source"], metadata=file_meta
        )

    def ingest_files(self, filepaths: list[str],
                     metadata: dict | None = None) -> int:
        """Load and ingest multiple files.

        Args:
            filepaths: List of file paths.
            metadata: Additional metadata applied to all files.

        Returns:
            Total number of chunks created.
        """
        total = 0
        for fp in filepaths:
            total += self.ingest_file(fp, metadata=metadata)
        return total

    # -------------------------------------------------------------------------
    # Retrieval
    # -------------------------------------------------------------------------

    def retrieve(self, query: str, n_results: int = 5,
                 where: dict | None = None) -> list[dict]:
        """Retrieve relevant chunks for a query.

        Args:
            query: The search query.
            n_results: Number of results to return.
            where: Optional metadata filter.

        Returns:
            List of result dicts with text, source, distance, metadata.
        """
        kwargs: dict[str, Any] = {
            "query_texts": [query],
            "n_results": min(n_results, max(self.collection.count(), 1)),
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        formatted = []
        for i in range(len(results["documents"][0])):
            formatted.append({
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i].get("source", "unknown"),
                "distance": results["distances"][0][i],
                "metadata": results["metadatas"][0][i],
                "id": results["ids"][0][i],
            })
        return formatted

    def multi_query_retrieve(self, question: str, n_queries: int = 3,
                             n_per_query: int = 3,
                             where: dict | None = None) -> list[dict]:
        """Generate multiple search queries and merge retrieval results.

        Args:
            question: The user's question.
            n_queries: Number of alternative queries to generate.
            n_per_query: Results per query.
            where: Optional metadata filter.

        Returns:
            Deduplicated, ranked list of result dicts.
        """
        queries = self._generate_search_queries(question, n_queries)
        all_results: dict[str, dict] = {}

        for q in queries:
            for result in self.retrieve(q, n_results=n_per_query, where=where):
                rid = result["id"]
                if rid not in all_results:
                    result["matched_queries"] = [q]
                    all_results[rid] = result
                else:
                    all_results[rid]["matched_queries"].append(q)
                    all_results[rid]["distance"] = min(
                        all_results[rid]["distance"], result["distance"]
                    )

        ranked = sorted(
            all_results.values(),
            key=lambda x: (-len(x.get("matched_queries", [])), x["distance"]),
        )
        return ranked

    def rerank(self, question: str, chunks: list[dict],
               top_k: int = 3) -> list[dict]:
        """Rerank retrieved chunks using LLM-based relevance scoring.

        Args:
            question: The user's question.
            chunks: Retrieved chunks to rerank.
            top_k: Number of top results to return.

        Returns:
            Reranked list of top-k chunks with relevance_score added.
        """
        scored = []
        for chunk in chunks:
            response = self._llm.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{
                    "role": "system",
                    "content": "Rate relevance of this text to the question. "
                               "Respond with ONLY a number from 0 to 10."
                }, {
                    "role": "user",
                    "content": f"Question: {question}\n\nText: {chunk['text']}"
                }],
                temperature=0,
                max_tokens=5,
            )
            try:
                score = float(
                    response.choices[0].message.content.strip()
                )
            except ValueError:
                score = 0.0
            scored.append({**chunk, "relevance_score": score})

        scored.sort(key=lambda x: x["relevance_score"], reverse=True)
        return scored[:top_k]

    # -------------------------------------------------------------------------
    # Query (Generation)
    # -------------------------------------------------------------------------

    def query(self, question: str, n_results: int = 5,
              use_multi_query: bool = False,
              use_reranking: bool = False,
              rerank_top_k: int = 3,
              where: dict | None = None,
              use_conversation_history: bool = False) -> dict:
        """Full RAG pipeline: retrieve → (optionally rerank) → generate answer.

        Args:
            question: The user's question.
            n_results: Number of chunks to retrieve.
            use_multi_query: Generate multiple search queries.
            use_reranking: Rerank results with LLM.
            rerank_top_k: Top-k after reranking.
            where: Optional metadata filter.
            use_conversation_history: Rewrite query with conversation context.

        Returns:
            Dict with question, answer, sources, retrieved_chunks.
        """
        search_query = question
        if use_conversation_history and self.conversation_history:
            search_query = self._contextualize_query(question)

        if use_multi_query:
            chunks = self.multi_query_retrieve(
                search_query, n_per_query=n_results, where=where
            )
        else:
            chunks = self.retrieve(search_query, n_results=n_results,
                                   where=where)

        if use_reranking and chunks:
            chunks = self.rerank(question, chunks, top_k=rerank_top_k)

        context_parts = []
        for i, chunk in enumerate(chunks):
            context_parts.append(
                f"[Source {i + 1}: {chunk['source']}]\n{chunk['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        prompt = (
            f"Answer based ONLY on the following context. "
            f"Cite sources using [Source N] notation. "
            f"If the context doesn't contain the answer, say so.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}"
        )

        messages: list[dict] = [
            {"role": "system", "content": self.system_prompt}
        ]
        if use_conversation_history:
            messages.extend(self.conversation_history[-10:])
        messages.append({"role": "user", "content": prompt})

        response = self._llm.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0,
        )
        answer = response.choices[0].message.content

        if use_conversation_history:
            self.conversation_history.append(
                {"role": "user", "content": question}
            )
            self.conversation_history.append(
                {"role": "assistant", "content": answer}
            )

        return {
            "question": question,
            "search_query": search_query,
            "answer": answer,
            "sources": list({c["source"] for c in chunks}),
            "retrieved_chunks": chunks,
            "context": context,
        }

    # -------------------------------------------------------------------------
    # Conversation Management
    # -------------------------------------------------------------------------

    def reset_conversation(self) -> None:
        """Clear conversation history."""
        self.conversation_history = []

    # -------------------------------------------------------------------------
    # Collection Management
    # -------------------------------------------------------------------------

    def get_stats(self) -> dict:
        """Return statistics about the pipeline.

        Returns:
            Dict with collection stats and configuration.
        """
        return {
            "collection_name": self.collection_name,
            "total_chunks": self.collection.count(),
            "documents_ingested": self._doc_count,
            "model": self.model,
            "chunk_strategy": self.chunk_strategy,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "conversation_turns": len(self.conversation_history) // 2,
        }

    def delete_by_source(self, source: str) -> None:
        """Delete all chunks from a specific source document.

        Args:
            source: The source identifier to delete.
        """
        self.collection.delete(where={"source": source})

    # -------------------------------------------------------------------------
    # Private Helpers
    # -------------------------------------------------------------------------

    def _generate_search_queries(self, question: str,
                                 n_queries: int) -> list[str]:
        """Use the LLM to generate diverse search queries."""
        response = self._llm.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "system",
                "content": (
                    f"Generate {n_queries} different search queries for a "
                    f"vector database based on the user's question. "
                    f"Each should capture a different angle or phrasing. "
                    f"Return ONLY a JSON array of strings."
                ),
            }, {
                "role": "user",
                "content": question,
            }],
            temperature=0.7,
        )
        raw = response.choices[0].message.content.strip()
        raw = raw.strip("`").strip()
        if raw.startswith("json"):
            raw = raw[4:].strip()
        try:
            queries = json.loads(raw)
            return queries if isinstance(queries, list) else [question]
        except json.JSONDecodeError:
            return [question]

    def _contextualize_query(self, question: str) -> str:
        """Rewrite a follow-up question to be self-contained."""
        history_text = "\n".join(
            f"{m['role'].title()}: {m['content']}"
            for m in self.conversation_history[-6:]
        )
        response = self._llm.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "system",
                "content": (
                    "Rewrite the user's latest question to be fully "
                    "self-contained using conversation context. "
                    "Return ONLY the rewritten question."
                ),
            }, {
                "role": "user",
                "content": (
                    f"Conversation:\n{history_text}\n\n"
                    f"Latest question: {question}"
                ),
            }],
            temperature=0,
        )
        return response.choices[0].message.content.strip()


# ============================================================================
# Module Self-Test
# ============================================================================

if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()

    print("=" * 60)
    print("RAG Pipeline — Self Test")
    print("=" * 60)

    # test chunking
    print("\n--- Chunking Strategies ---")
    sample = (
        "First sentence here. Second sentence follows. "
        "Third sentence now. Fourth one too. Fifth and final sentence."
    )
    for strategy in ["fixed", "recursive", "sentences"]:
        chunks = chunk_text(sample, strategy=strategy, chunk_size=80,
                            overlap=20, sentences_per_chunk=2,
                            overlap_sentences=1)
        print(f"  {strategy}: {len(chunks)} chunks")
        for c in chunks[:2]:
            print(f"    \"{c[:60]}...\"" if len(c) > 60 else f"    \"{c}\"")

    # test file loading
    print("\n--- File Loading ---")
    test_dir = "self_test_docs"
    os.makedirs(test_dir, exist_ok=True)
    test_content = "# Test Doc\n\nThis is a test document about refund policies. " \
                   "Customers can get a full refund within 30 days."
    test_path = os.path.join(test_dir, "test.md")
    with open(test_path, "w") as f:
        f.write(test_content)
    doc = load_file(test_path)
    print(f"  Loaded: {doc['source']} ({doc['size']} chars, type: {doc['type']})")

    # test pipeline (requires OPENAI_API_KEY)
    if os.getenv("OPENAI_API_KEY"):
        print("\n--- RAG Pipeline ---")
        rag = RAGPipeline(collection_name="self_test")
        n = rag.ingest_text(
            test_content, source="test.md",
            metadata={"category": "policy"},
        )
        print(f"  Ingested: {n} chunks")
        print(f"  Stats: {rag.get_stats()}")

        result = rag.query("What is the refund policy?")
        print(f"  Q: {result['question']}")
        print(f"  A: {result['answer'][:200]}")
        print(f"  Sources: {result['sources']}")
    else:
        print("\n  ⚠ Skipping pipeline test — OPENAI_API_KEY not set")

    # cleanup
    import shutil
    shutil.rmtree(test_dir, ignore_errors=True)

    print("\n" + "=" * 60)
    print("Self-test complete!")
    print("=" * 60)
