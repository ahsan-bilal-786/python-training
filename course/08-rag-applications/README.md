# Module 08: RAG Applications

Build "chat with your documents" apps by combining the semantic search from Module 07 with LLM generation. RAG (Retrieval-Augmented Generation) is the #1 most important pattern in production AI applications — it lets LLMs answer questions about YOUR data without retraining.

**Duration**: 4-5 days
**Prerequisites**: [Module 07 — Embeddings & Vectors](../07-embeddings-and-vectors/)

## What You'll Learn

1. Understand the RAG architecture — retrieval, augmentation, and generation working together
2. Load and chunk documents from multiple sources (text, markdown, PDF, web)
3. Build a basic RAG pipeline — from raw documents to sourced answers
4. Implement advanced RAG techniques — multi-query, reranking, hybrid search, contextual compression
5. Evaluate RAG quality — retrieval precision, answer faithfulness, answer relevance
6. Handle conversation history in RAG — follow-up questions and context tracking

## Why RAG Matters

> LLMs know a lot, but not YOUR data. RAG gives them access to your documents, databases, and knowledge bases without retraining.

GPT-4 was trained on a snapshot of the internet. It doesn't know about your company's internal docs, your product specs, last week's meeting notes, or your codebase. Fine-tuning is expensive and slow. RAG is the practical solution: at query time, find the relevant documents and hand them to the LLM as context.

**JS analogy**: Think of it like server-side rendering with dynamic data. Instead of baking everything into the model (static site), you fetch the relevant data at request time and inject it into the prompt (SSR with a database call). Same model, different context, different answers.

```
User Question: "What's our refund policy?"
        │
        ▼
┌─────────────────┐
│   Embed Query    │  → [0.12, -0.45, 0.78, ...]
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Vector Search   │  → Find top-k relevant chunks from your docs
│   (ChromaDB)     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Build Prompt    │  → "Answer based on this context: {chunks}"
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   LLM Generate   │  → "Our refund policy allows returns within 30 days..."
│   (GPT-4o-mini)  │
└─────────────────┘
```

## Notebooks

| # | Notebook | What You'll Build |
|---|----------|-------------------|
| 1 | [Basic RAG](./01_basic_rag.ipynb) | Complete RAG pipeline from scratch |
| 2 | [Advanced RAG](./02_advanced_rag.ipynb) | Multi-query, reranking, hybrid search |
| 3 | [RAG Evaluation](./03_rag_evaluation.ipynb) | Automated quality measurement system |

## Reusable Module

The [rag_pipeline.py](./rag_pipeline.py) module provides a production-ready `RAGPipeline` class that wraps document loading, chunking, vector storage, retrieval, and generation into a clean API. You'll reuse this in Module 10's FastAPI app.

```python
from rag_pipeline import RAGPipeline

rag = RAGPipeline(collection_name="my_docs")
rag.ingest_files(["docs/guide.md", "docs/faq.md"])
answer = rag.query("What is the refund policy?")
print(answer["answer"])
print(answer["sources"])
```

## Exercises

After finishing the notebooks, solidify your understanding with [exercises.py](./exercises.py) — 8 exercises covering document loading, chunking, basic and advanced RAG, evaluation, and building a "chat with your docs" app.

```bash
cd course/08-rag-applications
python exercises.py
```

## Mini-Project: Chat With Your Docs

By the end of this module you'll build a complete "chat with your docs" application that can:

- Load documents from multiple formats (text, markdown, PDF)
- Chunk them intelligently with overlap for context preservation
- Store embeddings in ChromaDB for fast retrieval
- Answer questions with sourced, grounded answers
- Handle multi-turn conversations with follow-up questions
- Show which document chunks informed each answer

Detailed instructions are in the exercises (Exercise 8).

## External Resources

- [LangChain RAG Tutorial](https://python.langchain.com/docs/tutorials/rag/) — official walkthrough of the RAG pattern
- [LangChain Document Loaders](https://python.langchain.com/docs/integrations/document_loaders/) — loaders for every file format
- [LangChain Text Splitters](https://python.langchain.com/docs/how_to/#text-splitters) — chunking strategies explained
- [ChromaDB Documentation](https://docs.trychroma.com/) — vector database used throughout
- [RAG and Generative AI (AWS)](https://docs.aws.amazon.com/sagemaker/latest/dg/jumpstart-foundation-models-customize-rag.html) — production RAG patterns
- [Pinecone RAG Guide](https://www.pinecone.io/learn/retrieval-augmented-generation/) — conceptual deep-dive

## Key Takeaways

- **RAG = Retrieve + Augment + Generate** — find relevant docs, stuff them into the prompt, let the LLM answer using that context.
- **Chunking is critical** — bad chunking = bad retrieval = bad answers. Experiment with chunk size, overlap, and strategy.
- **Basic RAG gets you 80%** — a simple pipeline with good chunking and a clear prompt template handles most use cases.
- **Advanced techniques matter at scale** — multi-query, reranking, and hybrid search push quality from good to great.
- **Always evaluate** — measure retrieval precision, answer faithfulness, and answer relevance. "It seems to work" isn't enough for production.
- **Conversation history changes everything** — users ask follow-up questions. Your RAG pipeline needs to handle "What about their pricing?" after "Tell me about Acme Corp."

## Next Step

Now that you can build RAG applications that chat with documents, move on to [Module 09: AI Agents](../09-ai-agents/) to build AI systems that can take actions — search the web, call APIs, and execute multi-step plans autonomously.
