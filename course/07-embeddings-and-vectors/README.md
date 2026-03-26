# Module 07: Embeddings & Vector Databases

Learn how to turn text into numbers that capture meaning, store them in vector databases, and build semantic search — the core technology behind RAG, recommendation systems, and every modern AI search feature. By the end of this module, you'll build a semantic search engine for your own documents.

**Duration**: 3-4 days
**Prerequisites**: [Module 06 — LLM APIs & Prompting](../06-llm-apis-and-prompting/)

## What You'll Learn

1. Generate embeddings with OpenAI and open-source models (sentence-transformers)
2. Understand vector similarity — cosine similarity, distance metrics, and why they matter
3. Use ChromaDB to store, query, and manage vector collections
4. Build a complete semantic search pipeline — chunking, embedding, storing, querying
5. Evaluate search quality and combine keyword + semantic search (hybrid search)

## Why This Matters

> Embeddings turn meaning into math. Vector databases let you search by meaning instead of keywords. This is the foundation of RAG.

Traditional search (Elasticsearch, Algolia, SQL `LIKE`) matches keywords. A user searching "how to fix a broken heart" gets plumbing results. Semantic search understands the user *means* emotions, not pipes. That's what embeddings enable.

**JS analogy**: Think of it like Elasticsearch or Algolia, but instead of matching keywords, it understands what you MEAN. The embedding is like a fingerprint for meaning — similar meanings have similar fingerprints.

```
Your Text → Embedding Model → [0.023, -0.841, 0.517, ...] (1536 floats)
                                        ↓
                              Vector Database (ChromaDB)
                                        ↓
                              "Find me similar documents" → Semantic Search
                                        ↓
                              Feed to LLM as context → RAG (Module 08)
```

## Notebooks

| # | Notebook | What You'll Build |
|---|----------|-------------------|
| 1 | [Embedding Models](./01_embedding_models.ipynb) | Embedding generator + similarity calculator |
| 2 | [Vector Databases](./02_vector_databases.ipynb) | ChromaDB-powered document store |
| 3 | [Semantic Search](./03_semantic_search.ipynb) | Complete semantic search engine |

## Reusable Module

The [vector_store.py](./vector_store.py) module wraps ChromaDB into a clean `VectorStore` class you'll reuse in Module 08 (RAG) and beyond. It handles embedding, chunking, storage, and querying.

```python
from vector_store import VectorStore

store = VectorStore("my_docs")
store.add_documents(["doc1.md", "doc2.md"], metadata={"source": "notes"})
results = store.search("how does authentication work?", n_results=5)
```

## Exercises

After finishing the notebooks, solidify your understanding with [exercises.py](./exercises.py) — 8 exercises covering embedding generation, similarity, ChromaDB, chunking, and building a product search feature.

```bash
cd course/07-embeddings-and-vectors
python exercises.py
```

## Mini-Project: Document Search Engine

By the end of this module you'll build a semantic search engine that can:

- Load markdown files or text documents from a folder
- Chunk them into search-friendly pieces with overlap
- Embed and store them in ChromaDB
- Search by natural language query and return ranked results
- Display results with source, relevance score, and highlighted context

Detailed instructions are in Notebook 03.

## External Resources

- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings) — official docs on their embedding models
- [Sentence-Transformers Documentation](https://www.sbert.net/) — the go-to library for open-source embeddings
- [ChromaDB Documentation](https://docs.trychroma.com/) — vector database we use throughout
- [Pinecone Learning Center](https://www.pinecone.io/learn/) — excellent conceptual articles on vector search
- [Jay Alammar: The Illustrated Word2Vec](https://jalammar.github.io/illustrated-word2vec/) — visual explanation of word embeddings
- [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard) — compare embedding models

## Key Takeaways

- **Embeddings are meaning as numbers** — similar meanings produce similar vectors, regardless of the exact words used.
- **Cosine similarity is your go-to metric** — it measures the angle between vectors, ignoring magnitude. 1.0 = identical, 0 = unrelated.
- **Chunking matters more than you think** — how you split documents directly affects search quality. Too big and you lose specificity; too small and you lose context.
- **ChromaDB is perfect for prototyping** — it's simple, local, and handles embedding for you. Use Pinecone or similar for production scale.
- **Hybrid search beats pure semantic** — combining keyword (BM25) and semantic search handles both exact matches and meaning-based queries.
- **Open-source models are competitive** — sentence-transformers models are free, fast, and often good enough for production.

## Next Step

Now that you can embed text, store vectors, and search by meaning, move on to [Module 08: RAG Applications](../08-rag-applications/) to build "chat with your documents" apps by combining semantic search with LLM generation.
