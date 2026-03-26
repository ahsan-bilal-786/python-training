"""
Module 08 Exercises: RAG Applications
======================================

8 exercises covering document loading, chunking, basic and advanced RAG,
evaluation, and building a "chat with your docs" app:
  - Load and chunk different document types (1)
  - Build a basic RAG pipeline from scratch — no LangChain (2)
  - Implement multi-query retrieval (3)
  - Add metadata filtering to RAG (4)
  - Evaluate retrieval precision on a test set (5)
  - Implement LLM-as-judge for faithfulness (6)
  - Build conversation-aware RAG (7)
  - Mini-project: "Chat with your docs" complete app (8)

Each exercise has:
  - A docstring explaining what to build
  - A function stub for you to fill in
  - Test guidance

Instructions:
  1. Read each docstring carefully
  2. Replace the `pass` with your implementation
  3. Run this file: python exercises.py
  4. Exercises need OPENAI_API_KEY in your .env (for LLM calls)
  5. Exercises build on each other — do them in order

Tips:
  - Review the relevant notebook section if stuck
  - ChromaDB handles embedding for you if you don't provide vectors
  - Use the rag_pipeline.py module for reference (but try building from scratch first)
"""

import os
from dotenv import load_dotenv

load_dotenv()


# ============================================================================
# Exercise 1: Load and Chunk Different Document Types
# ============================================================================

def load_and_chunk(sources, chunk_size=400, chunk_overlap=80):
    """
    Load documents from file paths and chunk them for RAG.

    Steps:
      1. For each source path, detect the file type (.txt, .md, .pdf)
      2. Load the content (text/markdown: read directly; PDF: use pypdf)
      3. Chunk each document using recursive character splitting:
         - Try splitting on "\\n\\n" first (paragraphs)
         - Then "\\n" (lines), then ". " (sentences), then " " (words)
         - Each chunk should be <= chunk_size characters
      4. Add chunk_overlap characters of overlap between consecutive chunks
      5. Return all chunks with metadata tracking the source

    Args:
      sources (list[str]): File paths to load
      chunk_size (int): Maximum characters per chunk
      chunk_overlap (int): Characters shared between consecutive chunks

    Returns:
      list[dict]: Each dict has:
        {
          'text': str (the chunk text),
          'source': str (filename of the source document),
          'chunk_index': int (0-based index of this chunk within its source),
          'total_chunks': int (total chunks from this source),
        }

    Example:
      >>> # Create test files first
      >>> with open("/tmp/test.md", "w") as f:
      ...     f.write("# Hello\\n\\nThis is a test document.\\n\\nIt has multiple paragraphs.")
      >>> chunks = load_and_chunk(["/tmp/test.md"], chunk_size=50, chunk_overlap=10)
      >>> len(chunks) >= 1
      True
      >>> chunks[0]['source']
      'test.md'

    Hints:
      - os.path.splitext(filepath)[1] gives the file extension
      - For PDF: from pypdf import PdfReader; reader.pages[i].extract_text()
      - Start with the largest separator, build up chunks until chunk_size
      - To add overlap: prepend the last N chars of the previous chunk
    """
    pass


# ============================================================================
# Exercise 2: Build a Basic RAG Pipeline from Scratch (No LangChain)
# ============================================================================

def basic_rag_pipeline(documents, question, n_results=3):
    """
    Build a complete RAG pipeline from scratch using only ChromaDB and OpenAI.

    Steps:
      1. Create an in-memory ChromaDB client and collection
      2. Add all documents to the collection (ChromaDB handles embedding)
      3. Query the collection with the user's question
      4. Build a RAG prompt: "Answer based ONLY on this context: {chunks}"
      5. Call OpenAI's chat completions API with the prompt
      6. Return the answer with source information

    Args:
      documents (list[dict]): Each dict has 'text' (str) and 'source' (str)
      question (str): The user's question
      n_results (int): Number of chunks to retrieve

    Returns:
      dict with:
        {
          'question': str,
          'answer': str (the LLM's response),
          'sources': list[str] (source identifiers of retrieved chunks),
          'retrieved_texts': list[str] (the actual retrieved chunk texts),
          'num_chunks_searched': int (total chunks in the collection),
        }

    Example:
      >>> docs = [
      ...     {"text": "Our refund policy allows returns within 30 days.", "source": "policy.md"},
      ...     {"text": "Premium plan costs $99/month with unlimited features.", "source": "pricing.md"},
      ...     {"text": "Contact support at help@example.com for assistance.", "source": "support.md"},
      ... ]
      >>> result = basic_rag_pipeline(docs, "What is the refund policy?")
      >>> "30 days" in result['answer'].lower() or "30" in result['answer']
      True
      >>> "policy.md" in result['sources']
      True

    Hints:
      - import chromadb; client = chromadb.Client()
      - collection.add(documents=[texts], ids=[ids], metadatas=[metas])
      - collection.query(query_texts=[question], n_results=n_results)
      - from openai import OpenAI; client.chat.completions.create(...)
      - Use temperature=0 for deterministic answers
      - Include "Answer based ONLY on the following context" in your prompt
    """
    pass


# ============================================================================
# Exercise 3: Implement Multi-Query Retrieval
# ============================================================================

def multi_query_retrieve(collection, question, n_queries=3, n_per_query=3):
    """
    Generate multiple search queries from the user's question and merge results.

    Steps:
      1. Use OpenAI to generate n_queries different search queries from the
         user's question (each capturing a different angle/phrasing)
      2. For each generated query, retrieve n_per_query results from ChromaDB
      3. Merge results: deduplicate by chunk ID, keep the best distance
      4. Track which queries found each chunk
      5. Rank results: chunks found by more queries rank higher

    Args:
      collection: A ChromaDB collection to search
      question (str): The user's original question
      n_queries (int): Number of alternative queries to generate
      n_per_query (int): Results to retrieve per query

    Returns:
      dict with:
        {
          'original_question': str,
          'generated_queries': list[str] (the alternative queries),
          'results': list[dict] (merged results, each with:
            'text': str, 'source': str, 'distance': float,
            'matched_queries': list[str] (which queries found this chunk),
          ),
          'total_unique_chunks': int,
        }

    Example:
      >>> # Assumes collection is already set up
      >>> result = multi_query_retrieve(collection, "How do I get my PR merged?")
      >>> len(result['generated_queries']) == 3
      True
      >>> len(result['results']) >= 1
      True
      >>> all('matched_queries' in r for r in result['results'])
      True

    Hints:
      - Ask the LLM: "Generate N different search queries for: {question}"
      - Parse the response as a JSON array of strings
      - Use a dict keyed by chunk ID to deduplicate
      - Sort by (-len(matched_queries), distance) for ranking
    """
    pass


# ============================================================================
# Exercise 4: Add Metadata Filtering to RAG
# ============================================================================

def filtered_rag(documents, question, filter_key, filter_value, n_results=3):
    """
    Build a RAG pipeline with metadata filtering.

    Steps:
      1. Create a ChromaDB collection
      2. Add all documents with their metadata
      3. Run two queries:
         a. Unfiltered: retrieve top chunks from ALL documents
         b. Filtered: retrieve top chunks only from docs matching the filter
      4. Generate answers for both and compare

    Args:
      documents (list[dict]): Each dict has:
        'text' (str), 'source' (str), 'metadata' (dict with filterable fields)
      question (str): The user's question
      filter_key (str): Metadata key to filter on
      filter_value (str): Value to filter for
      n_results (int): Number of chunks to retrieve

    Returns:
      dict with:
        {
          'question': str,
          'unfiltered_answer': str,
          'filtered_answer': str,
          'unfiltered_sources': list[str],
          'filtered_sources': list[str],
          'total_documents': int,
          'filtered_documents': int (docs matching the filter),
        }

    Example:
      >>> docs = [
      ...     {"text": "Python web dev with FastAPI.", "source": "python.md", "metadata": {"lang": "python"}},
      ...     {"text": "React hooks guide.", "source": "react.md", "metadata": {"lang": "javascript"}},
      ...     {"text": "Django REST framework.", "source": "django.md", "metadata": {"lang": "python"}},
      ... ]
      >>> result = filtered_rag(docs, "web development", "lang", "python")
      >>> all("python" in s.lower() or "django" in s.lower() for s in result['filtered_sources'])
      True

    Hints:
      - collection.add(documents=texts, metadatas=metas, ids=ids)
      - Unfiltered: collection.query(query_texts=[q], n_results=n)
      - Filtered: collection.query(query_texts=[q], n_results=n, where={key: value})
      - Generate answers using OpenAI with the retrieved context
    """
    pass


# ============================================================================
# Exercise 5: Evaluate Retrieval Precision on a Test Set
# ============================================================================

def evaluate_retrieval(collection, test_set, k=3):
    """
    Evaluate retrieval quality using a labeled test set.

    Steps:
      1. For each test case, query the collection
      2. Compute precision@k: fraction of top-k results that are relevant
      3. Compute recall: fraction of relevant docs that were retrieved
      4. Compute Mean Reciprocal Rank: 1/rank of first relevant result
      5. Aggregate scores across all test cases

    Args:
      collection: A ChromaDB collection to search
      test_set (list[dict]): Each dict has:
        'question' (str): The query
        'relevant_docs' (list[str]): IDs of documents that should be retrieved
      k (int): Number of results to retrieve

    Returns:
      dict with:
        {
          'num_queries': int,
          'avg_precision_at_k': float (average precision@k across all queries),
          'avg_recall': float (average recall across all queries),
          'avg_mrr': float (average Mean Reciprocal Rank),
          'per_query': list[dict] (per-query scores, each with:
            'question': str, 'precision': float, 'recall': float, 'mrr': float,
            'retrieved_ids': list[str],
          ),
        }

    Example:
      >>> # Assumes collection has docs with IDs like "refund.md", "pricing.md"
      >>> test = [
      ...     {"question": "refund policy", "relevant_docs": ["refund.md"]},
      ...     {"question": "pricing plans", "relevant_docs": ["pricing.md"]},
      ... ]
      >>> result = evaluate_retrieval(collection, test, k=3)
      >>> 0 <= result['avg_precision_at_k'] <= 1
      True
      >>> 0 <= result['avg_mrr'] <= 1
      True

    Hints:
      - precision@k = (# relevant in top-k) / k
      - recall = (# relevant retrieved) / (# total relevant)
      - MRR = 1 / (rank of first relevant result), or 0 if none found
      - Use collection.query(query_texts=[q], n_results=k) to get results
      - results["ids"][0] gives the list of retrieved IDs
    """
    pass


# ============================================================================
# Exercise 6: Implement LLM-as-Judge for Faithfulness
# ============================================================================

def evaluate_faithfulness(question, answer, context):
    """
    Use an LLM to judge whether an answer is faithful to the provided context.

    Steps:
      1. Build a prompt that asks the LLM to evaluate faithfulness
      2. The LLM should check if every claim in the answer is supported by
         the context
      3. Parse the LLM's structured response (JSON)
      4. Return the evaluation scores

    Args:
      question (str): The original question
      answer (str): The RAG pipeline's answer to evaluate
      context (str): The retrieved context that was provided to the RAG pipeline

    Returns:
      dict with:
        {
          'score': float (0.0 to 1.0, where 1.0 = fully faithful),
          'is_faithful': bool (True if score >= 0.7),
          'unsupported_claims': list[str] (claims not supported by context),
          'reasoning': str (explanation of the judgment),
        }

    Example:
      >>> context = "Refunds are available within 30 days of purchase."
      >>> good = evaluate_faithfulness("Refund policy?", "Refunds within 30 days.", context)
      >>> good['score'] >= 0.7
      True
      >>> bad = evaluate_faithfulness("Refund policy?", "Refunds within 60 days.", context)
      >>> bad['score'] < 0.7
      True

    Hints:
      - Use a system prompt that instructs the LLM to be an evaluation judge
      - Ask it to respond with JSON: {"score": float, "unsupported_claims": [...], "reasoning": "..."}
      - Use temperature=0 for consistent evaluations
      - json.loads() to parse the response
      - Handle markdown code fences in the response (strip ``` and ```json)
    """
    pass


# ============================================================================
# Exercise 7: Build Conversation-Aware RAG
# ============================================================================

def conversation_rag(collection, conversation):
    """
    Build a RAG pipeline that handles multi-turn conversations.

    Steps:
      1. Process each message in the conversation sequentially
      2. For follow-up questions, use the LLM to rewrite them as standalone
         queries incorporating conversation context
      3. Use the rewritten query for retrieval
      4. Generate answers with the full conversation history as context
      5. Return the full conversation with search queries and answers

    Args:
      collection: A ChromaDB collection to search
      conversation (list[str]): List of user messages (in order)

    Returns:
      dict with:
        {
          'turns': list[dict] (one per message, each with:
            'user_message': str (original message),
            'search_query': str (rewritten/original query used for search),
            'answer': str (assistant's response),
            'sources': list[str] (sources used),
          ),
          'total_turns': int,
        }

    Example:
      >>> # Assumes collection has engineering and pricing docs
      >>> convo = [
      ...     "Tell me about the deployment process",
      ...     "What about on weekends?",  # follow-up — needs context
      ...     "Who approves hotfixes?",   # follow-up
      ... ]
      >>> result = conversation_rag(collection, convo)
      >>> result['total_turns'] == 3
      True
      >>> result['turns'][1]['search_query'] != "What about on weekends?"
      True  # should be rewritten to include "deployment" context

    Hints:
      - Track conversation history as a list of {"role": ..., "content": ...}
      - For the first message, use it directly as the search query
      - For follow-ups, ask the LLM: "Rewrite this to be self-contained: {question}"
      - Include the conversation history in the rewrite prompt
      - Use the rewritten query for ChromaDB search
      - Include history in the final LLM call for coherent answers
    """
    pass


# ============================================================================
# Exercise 8: Mini-Project — "Chat With Your Docs" Complete App
# ============================================================================

def chat_with_docs(doc_folder, questions):
    """
    Build a complete "chat with your docs" application.

    This is the mini-project for Module 08. Combine everything you've learned:
    document loading, chunking, vector storage, retrieval, and generation.

    Steps:
      1. Load ALL documents from the given folder (.txt, .md files)
      2. Chunk them with recursive splitting (chunk_size=500, overlap=100)
      3. Store in ChromaDB with source metadata
      4. For each question:
         a. Retrieve top-5 relevant chunks
         b. Build a grounded RAG prompt with source citation instructions
         c. Generate an answer using GPT-4o-mini
         d. Track which sources were used
      5. Return a structured chat history

    Args:
      doc_folder (str): Path to folder containing documents
      questions (list[str]): Questions to ask (processed sequentially,
        with conversation history for follow-ups)

    Returns:
      dict with:
        {
          'documents_loaded': int (number of files ingested),
          'total_chunks': int (total chunks in the vector store),
          'chat': list[dict] (one per question, each with:
            'question': str,
            'answer': str,
            'sources': list[str] (unique source files used),
            'num_chunks_retrieved': int,
          ),
          'sources_summary': dict (filename → number of times cited),
        }

    Example:
      >>> # Create a test folder with sample docs
      >>> os.makedirs("/tmp/test_docs", exist_ok=True)
      >>> with open("/tmp/test_docs/policy.md", "w") as f:
      ...     f.write("Refunds within 30 days. No refunds on digital products.")
      >>> with open("/tmp/test_docs/pricing.md", "w") as f:
      ...     f.write("Starter: $49/month. Pro: $199/month. Enterprise: custom.")
      >>> result = chat_with_docs("/tmp/test_docs", ["What's the refund policy?"])
      >>> result['documents_loaded'] == 2
      True
      >>> len(result['chat']) == 1
      True

    Hints:
      - os.listdir(doc_folder) to find files
      - Filter for .txt and .md extensions
      - Use the chunking and RAG functions from earlier exercises
      - Or import from rag_pipeline: from rag_pipeline import RAGPipeline
      - Track sources across all questions using collections.Counter
      - Remember to handle the folder not existing gracefully
    """
    pass


# ============================================================================
# Test Runner
# ============================================================================

def run_tests():
    """Run basic tests for all exercises."""

    print("=" * 60)
    print("Module 08 Exercise Tests")
    print("=" * 60)

    has_openai_key = bool(os.getenv("OPENAI_API_KEY"))

    if not has_openai_key:
        print("\n⚠ OPENAI_API_KEY not found — most exercises need it.")
        print("  Set it in course/.env to run the full test suite.")
        print("  Exercise 1 (load/chunk) and 5 (retrieval eval) work without it.\n")

    # --- set up sample data for tests ---

    test_dir = "test_exercise_docs"
    os.makedirs(test_dir, exist_ok=True)

    sample_files = {
        "policy.md": "# Refund Policy\n\nCustomers can request a full refund within 30 days of purchase. After 30 days, a 50% refund is available up to 90 days. No refunds after 90 days. Digital products are non-refundable once downloaded.",
        "pricing.md": "# Pricing\n\nStarter plan: $49/month (up to 10 data sources). Professional plan: $199/month (up to 50 data sources). Enterprise plan: Custom pricing (unlimited sources). All plans include a 14-day free trial.",
        "remote.md": "# Remote Work\n\nAll employees can work remotely up to 3 days per week. Core hours are 10am-3pm in your local timezone. Manager approval needed for full-remote. International remote work requires HR approval.",
        "api.md": "# API Docs\n\nAll API requests require a Bearer token in the Authorization header. Rate limits: 1000 req/min for Professional, 5000 for Enterprise. Use /api/v2/auth/refresh to renew tokens.",
        "benefits.md": "# Benefits\n\nHealth insurance: Basic ($0), Standard ($200/mo), Premium ($350/mo). 401k: Company matches 100% up to 4% of salary. Professional development: $2,500/year.",
    }

    for filename, content in sample_files.items():
        with open(os.path.join(test_dir, filename), "w") as f:
            f.write(content)

    # --- test exercise 1: load_and_chunk ---

    print("\n--- Exercise 1: Load and Chunk ---")
    try:
        filepaths = [os.path.join(test_dir, f) for f in sorted(os.listdir(test_dir))]
        result = load_and_chunk(filepaths, chunk_size=200, chunk_overlap=40)
        assert isinstance(result, list), "Should return a list"
        assert len(result) >= len(filepaths), f"Should have at least {len(filepaths)} chunks"
        assert all(isinstance(c, dict) for c in result), "Each item should be a dict"
        assert all("text" in c and "source" in c for c in result), "Each chunk needs 'text' and 'source'"
        assert all(c["source"] for c in result), "Source should not be empty"
        sources = set(c["source"] for c in result)
        print(f"  ✓ load_and_chunk works: {len(result)} chunks from {len(sources)} sources")
        for src in sorted(sources):
            count = sum(1 for c in result if c["source"] == src)
            print(f"    {src}: {count} chunks")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    # --- test exercise 2: basic_rag_pipeline ---

    print("\n--- Exercise 2: Basic RAG Pipeline ---")
    if has_openai_key:
        try:
            docs = [
                {"text": sample_files["policy.md"], "source": "policy.md"},
                {"text": sample_files["pricing.md"], "source": "pricing.md"},
                {"text": sample_files["remote.md"], "source": "remote.md"},
            ]
            result = basic_rag_pipeline(docs, "What is the refund policy?")
            assert isinstance(result, dict), "Should return a dict"
            assert "answer" in result, "Should have 'answer' key"
            assert "sources" in result, "Should have 'sources' key"
            assert len(result["answer"]) > 10, "Answer should not be empty"
            print(f"  ✓ basic_rag_pipeline works:")
            print(f"    Q: What is the refund policy?")
            print(f"    A: {result['answer'][:150]}...")
            print(f"    Sources: {result['sources']}")
        except (AssertionError, TypeError) as e:
            if isinstance(e, TypeError):
                print("  ✗ Not implemented yet (returns None)")
            else:
                print(f"  ✗ Failed: {e}")
    else:
        print("  ℹ Skipped (needs OPENAI_API_KEY)")

    # --- test exercise 3: multi_query_retrieve ---

    print("\n--- Exercise 3: Multi-Query Retrieval ---")
    if has_openai_key:
        try:
            import chromadb
            test_client = chromadb.Client()
            test_coll = test_client.create_collection(name="ex3_test")
            for i, (fn, content) in enumerate(sample_files.items()):
                test_coll.add(documents=[content], ids=[fn], metadatas=[{"source": fn}])

            result = multi_query_retrieve(test_coll, "How do I get a refund?")
            assert isinstance(result, dict), "Should return a dict"
            assert "generated_queries" in result, "Should have 'generated_queries'"
            assert "results" in result, "Should have 'results'"
            assert len(result["generated_queries"]) >= 2, "Should generate multiple queries"
            assert len(result["results"]) >= 1, "Should find at least 1 result"
            print(f"  ✓ multi_query_retrieve works:")
            print(f"    Generated queries: {result['generated_queries']}")
            print(f"    Results: {result['total_unique_chunks']} unique chunks")
            for r in result["results"][:3]:
                print(f"      [{r['distance']:.3f}] ({len(r['matched_queries'])} queries) {r['text'][:60]}...")
        except (AssertionError, TypeError) as e:
            if isinstance(e, TypeError):
                print("  ✗ Not implemented yet (returns None)")
            else:
                print(f"  ✗ Failed: {e}")
    else:
        print("  ℹ Skipped (needs OPENAI_API_KEY)")

    # --- test exercise 4: filtered_rag ---

    print("\n--- Exercise 4: Filtered RAG ---")
    if has_openai_key:
        try:
            docs = [
                {"text": "Python web development with FastAPI is fast.", "source": "python1.md", "metadata": {"lang": "python"}},
                {"text": "React hooks simplify state management.", "source": "react1.md", "metadata": {"lang": "javascript"}},
                {"text": "Django REST framework for building APIs.", "source": "python2.md", "metadata": {"lang": "python"}},
                {"text": "Vue.js reactive data binding.", "source": "vue1.md", "metadata": {"lang": "javascript"}},
            ]
            result = filtered_rag(docs, "web development frameworks", "lang", "python")
            assert isinstance(result, dict), "Should return a dict"
            assert "filtered_answer" in result, "Should have 'filtered_answer'"
            assert "unfiltered_answer" in result, "Should have 'unfiltered_answer'"
            assert result["total_documents"] == 4, f"Should have 4 total docs"
            print(f"  ✓ filtered_rag works:")
            print(f"    Unfiltered sources: {result['unfiltered_sources']}")
            print(f"    Filtered sources (python): {result['filtered_sources']}")
        except (AssertionError, TypeError) as e:
            if isinstance(e, TypeError):
                print("  ✗ Not implemented yet (returns None)")
            else:
                print(f"  ✗ Failed: {e}")
    else:
        print("  ℹ Skipped (needs OPENAI_API_KEY)")

    # --- test exercise 5: evaluate_retrieval ---

    print("\n--- Exercise 5: Evaluate Retrieval ---")
    try:
        import chromadb
        eval_client = chromadb.Client()
        eval_coll = eval_client.create_collection(name="ex5_eval")
        for fn, content in sample_files.items():
            eval_coll.add(documents=[content], ids=[fn], metadatas=[{"source": fn}])

        test_queries = [
            {"question": "refund policy", "relevant_docs": ["policy.md"]},
            {"question": "pricing plans", "relevant_docs": ["pricing.md"]},
            {"question": "remote work policy", "relevant_docs": ["remote.md"]},
            {"question": "API authentication", "relevant_docs": ["api.md"]},
        ]
        result = evaluate_retrieval(eval_coll, test_queries, k=3)
        assert isinstance(result, dict), "Should return a dict"
        assert "avg_precision_at_k" in result, "Should have 'avg_precision_at_k'"
        assert "avg_recall" in result, "Should have 'avg_recall'"
        assert "avg_mrr" in result, "Should have 'avg_mrr'"
        assert 0 <= result["avg_precision_at_k"] <= 1, "Precision should be 0-1"
        assert 0 <= result["avg_mrr"] <= 1, "MRR should be 0-1"
        assert result["num_queries"] == 4, f"Should have 4 queries"
        print(f"  ✓ evaluate_retrieval works:")
        print(f"    Precision@3: {result['avg_precision_at_k']:.2f}")
        print(f"    Recall: {result['avg_recall']:.2f}")
        print(f"    MRR: {result['avg_mrr']:.2f}")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    # --- test exercise 6: evaluate_faithfulness ---

    print("\n--- Exercise 6: LLM-as-Judge Faithfulness ---")
    if has_openai_key:
        try:
            context = "Customers can request a full refund within 30 days of purchase."
            good_answer = "You can get a full refund within 30 days of your purchase."
            bad_answer = "You can get a full refund within 60 days. We also offer free shipping."

            good_eval = evaluate_faithfulness("Refund policy?", good_answer, context)
            assert isinstance(good_eval, dict), "Should return a dict"
            assert "score" in good_eval, "Should have 'score'"
            assert "is_faithful" in good_eval, "Should have 'is_faithful'"
            assert good_eval["score"] >= 0.7, f"Good answer should score >= 0.7, got {good_eval['score']}"

            bad_eval = evaluate_faithfulness("Refund policy?", bad_answer, context)
            assert bad_eval["score"] < good_eval["score"], "Bad answer should score lower"

            print(f"  ✓ evaluate_faithfulness works:")
            print(f"    Good answer score: {good_eval['score']} (faithful: {good_eval['is_faithful']})")
            print(f"    Bad answer score: {bad_eval['score']} (faithful: {bad_eval['is_faithful']})")
            if bad_eval.get("unsupported_claims"):
                print(f"    Unsupported claims: {bad_eval['unsupported_claims']}")
        except (AssertionError, TypeError) as e:
            if isinstance(e, TypeError):
                print("  ✗ Not implemented yet (returns None)")
            else:
                print(f"  ✗ Failed: {e}")
    else:
        print("  ℹ Skipped (needs OPENAI_API_KEY)")

    # --- test exercise 7: conversation_rag ---

    print("\n--- Exercise 7: Conversation-Aware RAG ---")
    if has_openai_key:
        try:
            import chromadb
            convo_client = chromadb.Client()
            convo_coll = convo_client.create_collection(name="ex7_convo")
            for fn, content in sample_files.items():
                convo_coll.add(documents=[content], ids=[fn], metadatas=[{"source": fn}])

            convo = [
                "Tell me about the pricing plans",
                "Is there a free trial?",
                "What about the enterprise plan?",
            ]
            result = conversation_rag(convo_coll, convo)
            assert isinstance(result, dict), "Should return a dict"
            assert "turns" in result, "Should have 'turns'"
            assert result["total_turns"] == 3, f"Should have 3 turns"
            assert all("answer" in t for t in result["turns"]), "Each turn needs an answer"
            print(f"  ✓ conversation_rag works: {result['total_turns']} turns")
            for t in result["turns"]:
                print(f"    User: {t['user_message']}")
                print(f"    Search: {t['search_query'][:60]}...")
                print(f"    Answer: {t['answer'][:80]}...")
                print()
        except (AssertionError, TypeError) as e:
            if isinstance(e, TypeError):
                print("  ✗ Not implemented yet (returns None)")
            else:
                print(f"  ✗ Failed: {e}")
    else:
        print("  ℹ Skipped (needs OPENAI_API_KEY)")

    # --- test exercise 8: chat_with_docs ---

    print("\n--- Exercise 8: Chat With Your Docs (Mini-Project) ---")
    if has_openai_key:
        try:
            result = chat_with_docs(test_dir, [
                "What is the refund policy?",
                "How much does the Professional plan cost?",
                "How many days can I work remotely?",
            ])
            assert isinstance(result, dict), "Should return a dict"
            assert "documents_loaded" in result, "Should have 'documents_loaded'"
            assert "total_chunks" in result, "Should have 'total_chunks'"
            assert "chat" in result, "Should have 'chat'"
            assert result["documents_loaded"] >= 3, f"Should load at least 3 docs"
            assert len(result["chat"]) == 3, f"Should have 3 chat turns"
            assert all("answer" in c and "sources" in c for c in result["chat"]), \
                "Each chat turn needs 'answer' and 'sources'"
            print(f"  ✓ chat_with_docs works:")
            print(f"    Loaded: {result['documents_loaded']} docs → {result['total_chunks']} chunks")
            for c in result["chat"]:
                print(f"    Q: {c['question']}")
                print(f"    A: {c['answer'][:100]}...")
                print(f"    Sources: {c['sources']}")
                print()
            if result.get("sources_summary"):
                print(f"    Source usage: {dict(result['sources_summary'])}")
        except (AssertionError, TypeError) as e:
            if isinstance(e, TypeError):
                print("  ✗ Not implemented yet (returns None)")
            else:
                print(f"  ✗ Failed: {e}")
    else:
        print("  ℹ Skipped (needs OPENAI_API_KEY)")

    # --- cleanup ---

    import shutil
    shutil.rmtree(test_dir, ignore_errors=True)

    print("\n" + "=" * 60)
    print("Done! Implement the stubs and re-run to see tests pass.")
    print("Most exercises need OPENAI_API_KEY — set it in course/.env")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
