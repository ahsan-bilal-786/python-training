"""
Module 07 Exercises: Embeddings & Vector Databases
===================================================

8 exercises covering embedding generation, similarity, ChromaDB, chunking,
and building search features:
  - Generate embeddings and compute similarity (1)
  - Find the odd one out in a group of sentences (2)
  - Build a simple FAQ matcher (3)
  - Use ChromaDB to store and query documents (4)
  - Add metadata filtering to a search (5)
  - Implement document chunking (6)
  - Compare embedding models on the same data (7)
  - Build a "find similar" feature for a product catalog (8)

Each exercise has:
  - A docstring explaining what to build
  - A function stub for you to fill in
  - Test guidance

Instructions:
  1. Read each docstring carefully
  2. Replace the `pass` with your implementation
  3. Run this file: python exercises.py
  4. Exercise 1 needs OPENAI_API_KEY in your .env (others use local models)
  5. Exercises build on each other — do them in order

Tips:
  - Review the relevant notebook section if stuck
  - Use sentence-transformers for local embeddings (no API key needed)
  - ChromaDB handles embedding for you if you don't provide vectors
"""

import os
from dotenv import load_dotenv

load_dotenv()


# ============================================================================
# Exercise 1: Generate Embeddings and Compute Similarity
# ============================================================================

def embedding_similarity(text_a, text_b):
    """
    Generate embeddings for two texts and compute their cosine similarity.

    Steps:
      1. Use OpenAI's text-embedding-3-small model to embed both texts
      2. Compute cosine similarity between the two embeddings
      3. Return the embeddings and their similarity score

    Args:
      text_a (str): First text to embed
      text_b (str): Second text to embed

    Returns:
      dict with:
        {
          'embedding_a': list[float] (the embedding for text_a),
          'embedding_b': list[float] (the embedding for text_b),
          'dimensions': int (number of dimensions, should be 1536),
          'similarity': float (cosine similarity between -1 and 1),
        }

    Example:
      >>> result = embedding_similarity("I love dogs", "Dogs are great pets")
      >>> result['dimensions']
      1536
      >>> result['similarity'] > 0.5
      True

    Hints:
      - from openai import OpenAI
      - client.embeddings.create(model="text-embedding-3-small", input=text)
      - response.data[0].embedding gives you the vector
      - cosine_similarity = dot(a, b) / (norm(a) * norm(b))
      - Or use sklearn.metrics.pairwise.cosine_similarity
    """
    pass


# ============================================================================
# Exercise 2: Find the Odd One Out
# ============================================================================

def find_odd_one_out(sentences):
    """
    Given a list of sentences, find the one that is most different from
    the others based on embedding similarity.

    Steps:
      1. Embed all sentences using sentence-transformers (all-MiniLM-L6-v2)
      2. Compute the average similarity of each sentence to all others
      3. The sentence with the lowest average similarity is the odd one out

    Args:
      sentences (list[str]): List of 3+ sentences (one is different)

    Returns:
      dict with:
        {
          'odd_one_out': str (the sentence most different from the rest),
          'odd_index': int (its index in the input list),
          'avg_similarity': float (its average similarity to others),
          'all_avg_similarities': list[float] (avg similarity for each sentence),
        }

    Example:
      >>> result = find_odd_one_out([
      ...     "I love playing basketball",
      ...     "Football is an exciting sport",
      ...     "Tennis requires great agility",
      ...     "The stock market crashed today",
      ... ])
      >>> result['odd_one_out']
      'The stock market crashed today'
      >>> result['odd_index']
      3

    Hints:
      - from sentence_transformers import SentenceTransformer
      - model = SentenceTransformer("all-MiniLM-L6-v2")
      - model.encode(sentences) returns a numpy array
      - cosine_similarity from sklearn works on the full matrix
      - For each sentence, average its similarity to all OTHER sentences
    """
    pass


# ============================================================================
# Exercise 3: Build a Simple FAQ Matcher
# ============================================================================

def faq_matcher(question, faq_pairs):
    """
    Match a user question to the most relevant FAQ entry using embeddings.

    Steps:
      1. Embed all FAQ questions using sentence-transformers
      2. Embed the user's question
      3. Find the FAQ with highest cosine similarity to the user's question
      4. Return the matched FAQ and its answer

    Args:
      question (str): The user's question
      faq_pairs (list[tuple[str, str]]): List of (question, answer) tuples

    Returns:
      dict with:
        {
          'matched_question': str (the FAQ question that best matches),
          'answer': str (the corresponding answer),
          'confidence': float (cosine similarity score, 0 to 1),
          'faq_index': int (index of the matched FAQ in the input list),
        }

    Example:
      >>> faqs = [
      ...     ("How do I reset my password?", "Go to Settings > Security > Reset Password."),
      ...     ("What are your business hours?", "We're open Mon-Fri, 9am-5pm."),
      ...     ("How do I contact support?", "Email support@example.com or call 555-0123."),
      ... ]
      >>> result = faq_matcher("I forgot my password, how do I change it?", faqs)
      >>> result['matched_question']
      'How do I reset my password?'

    Hints:
      - Embed only the FAQ questions (not the answers)
      - The answer comes from the matching FAQ pair
      - Use cosine_similarity to compare the user question to all FAQ questions
      - np.argmax to find the best match
    """
    pass


# ============================================================================
# Exercise 4: Use ChromaDB to Store and Query Documents
# ============================================================================

def chromadb_basics(documents, queries):
    """
    Store documents in ChromaDB and search them with queries.

    Steps:
      1. Create an in-memory ChromaDB client
      2. Create a collection called "exercise_collection"
      3. Add all documents with auto-generated IDs
      4. Query with each provided query string
      5. Return the top result for each query

    Args:
      documents (list[str]): Documents to store
      queries (list[str]): Queries to search for

    Returns:
      dict with:
        {
          'num_documents': int (number of documents stored),
          'results': list[dict] (one per query, each with keys:
            'query': str, 'top_match': str, 'distance': float
          ),
        }

    Example:
      >>> docs = [
      ...     "Python is great for data science.",
      ...     "JavaScript powers the web.",
      ...     "Docker simplifies deployment.",
      ... ]
      >>> result = chromadb_basics(docs, ["web development"])
      >>> result['num_documents']
      3
      >>> "JavaScript" in result['results'][0]['top_match']
      True

    Hints:
      - import chromadb
      - client = chromadb.Client()
      - collection = client.create_collection(name="exercise_collection")
      - collection.add(documents=docs, ids=["doc_0", "doc_1", ...])
      - results = collection.query(query_texts=[query], n_results=1)
      - results["documents"][0][0] is the top match text
    """
    pass


# ============================================================================
# Exercise 5: Add Metadata Filtering to a Search
# ============================================================================

def filtered_search(documents, metadatas, query, filter_key, filter_value):
    """
    Store documents with metadata in ChromaDB and search with filters.

    Steps:
      1. Create a ChromaDB collection
      2. Add documents with their metadata
      3. Search for the query, filtering by the given metadata key/value
      4. Also search WITHOUT the filter for comparison
      5. Return both sets of results

    Args:
      documents (list[str]): Documents to store
      metadatas (list[dict]): Metadata for each document
      query (str): Search query
      filter_key (str): Metadata key to filter on
      filter_value (str): Metadata value to filter for

    Returns:
      dict with:
        {
          'unfiltered_results': list[str] (top 3 document texts without filter),
          'filtered_results': list[str] (top 3 document texts with filter),
          'unfiltered_count': int,
          'filtered_count': int,
        }

    Example:
      >>> docs = ["Python tutorial", "JS guide", "Python advanced", "JS basics"]
      >>> metas = [{"lang": "python"}, {"lang": "js"}, {"lang": "python"}, {"lang": "js"}]
      >>> result = filtered_search(docs, metas, "programming", "lang", "python")
      >>> all("python" in m.lower() or "Python" in m for m in result['filtered_results'])
      True

    Hints:
      - collection.add(documents=docs, metadatas=metas, ids=[...])
      - collection.query(query_texts=[query], where={filter_key: filter_value})
      - Remember to generate unique IDs
    """
    pass


# ============================================================================
# Exercise 6: Implement Document Chunking
# ============================================================================

def smart_chunker(text, strategy="sentences", **kwargs):
    """
    Split a document into chunks using different strategies.

    Implement two strategies:
      1. "fixed" — split by character count with overlap
      2. "sentences" — split by sentence count with overlap

    Args:
      text (str): The text to chunk
      strategy (str): "fixed" or "sentences"

    Keyword Args (for "fixed"):
      chunk_size (int): Max characters per chunk (default: 200)
      overlap (int): Characters shared between chunks (default: 50)

    Keyword Args (for "sentences"):
      sentences_per_chunk (int): Sentences per chunk (default: 3)
      overlap_sentences (int): Sentences shared between chunks (default: 1)

    Returns:
      list[str]: The text chunks

    Example:
      >>> text = "First. Second. Third. Fourth. Fifth."
      >>> chunks = smart_chunker(text, strategy="sentences", sentences_per_chunk=2, overlap_sentences=1)
      >>> len(chunks) >= 2
      True
      >>> "First." in chunks[0]
      True

    Hints:
      - For fixed: iterate with start += chunk_size - overlap
      - For sentences: split on r'(?<=[.!?])\\s+' using re.split
      - Handle edge cases: empty text, text shorter than chunk_size
      - kwargs.get("chunk_size", 200) for default parameter values
    """
    pass


# ============================================================================
# Exercise 7: Compare Embedding Models on the Same Data
# ============================================================================

def compare_models(text_pairs):
    """
    Compare two embedding models on the same text pairs.

    Steps:
      1. Load all-MiniLM-L6-v2 (384 dims, fast)
      2. Load all-mpnet-base-v2 (768 dims, better quality)
      3. For each text pair, compute cosine similarity with both models
      4. Return a comparison table

    Args:
      text_pairs (list[tuple[str, str]]): Pairs of texts to compare

    Returns:
      dict with:
        {
          'model_a': str (name of first model),
          'model_b': str (name of second model),
          'model_a_dims': int (dimensions for model A),
          'model_b_dims': int (dimensions for model B),
          'comparisons': list[dict] (one per pair, each with:
            'text_a': str, 'text_b': str,
            'similarity_a': float (model A similarity),
            'similarity_b': float (model B similarity),
          ),
        }

    Example:
      >>> pairs = [("I love cats", "Cats are wonderful")]
      >>> result = compare_models(pairs)
      >>> result['model_a_dims']
      384
      >>> result['model_b_dims']
      768
      >>> result['comparisons'][0]['similarity_a'] > 0
      True

    Hints:
      - from sentence_transformers import SentenceTransformer
      - model.get_sentence_embedding_dimension() for dims
      - Embed both texts, then cosine_similarity on the pair
      - Models may give slightly different similarity scores for the same pair
    """
    pass


# ============================================================================
# Exercise 8: Build a "Find Similar" Feature for a Product Catalog
# ============================================================================

def build_product_search(catalog, query, category_filter=None, top_k=3):
    """
    Build a "find similar products" feature using ChromaDB.

    Steps:
      1. Create a ChromaDB collection
      2. Add all products with their metadata (name, category, price)
      3. Search for products matching the query
      4. Optionally filter by category
      5. Return ranked results with product info

    Args:
      catalog (list[dict]): Products, each with keys:
        'name' (str), 'description' (str), 'category' (str), 'price' (float)
      query (str): What the user is looking for
      category_filter (str or None): Optional category to filter by
      top_k (int): Number of results to return

    Returns:
      dict with:
        {
          'query': str,
          'total_products': int (total in catalog),
          'results': list[dict] (top_k results, each with:
            'name': str, 'description': str, 'category': str,
            'price': float, 'distance': float,
          ),
        }

    Example:
      >>> catalog = [
      ...     {"name": "Laptop Pro", "description": "High-performance laptop for developers", "category": "electronics", "price": 1299.99},
      ...     {"name": "Coding Book", "description": "Learn Python programming from scratch", "category": "books", "price": 39.99},
      ...     {"name": "Mechanical Keyboard", "description": "RGB mechanical keyboard for programmers", "category": "electronics", "price": 149.99},
      ... ]
      >>> result = build_product_search(catalog, "tools for coding", top_k=2)
      >>> result['total_products']
      3
      >>> len(result['results']) == 2
      True

    Hints:
      - Store the description as the document (for embedding)
      - Store name, category, price as metadata
      - Use where={"category": category_filter} if category_filter is provided
      - ChromaDB metadata values must be str, int, float, or bool
      - Convert price to float if needed
    """
    pass


# ============================================================================
# Test Runner
# ============================================================================

def run_tests():
    """Run basic tests for all exercises."""

    print("=" * 60)
    print("Module 07 Exercise Tests")
    print("=" * 60)

    has_openai_key = bool(os.getenv("OPENAI_API_KEY"))

    if not has_openai_key:
        print("\n⚠ OPENAI_API_KEY not found — Exercise 1 will be skipped.")
        print("  Set it in course/.env to run the full test suite.")
        print("  Exercises 2-8 use local models (no API key needed).\n")

    # test exercise 1: embedding_similarity
    print("\n--- Exercise 1: Embedding Similarity ---")
    if has_openai_key:
        try:
            result = embedding_similarity("I love dogs", "Dogs are great pets")
            assert isinstance(result, dict), "Should return a dict"
            assert "embedding_a" in result, "Should have 'embedding_a' key"
            assert "similarity" in result, "Should have 'similarity' key"
            assert result["dimensions"] == 1536, "Should be 1536 dimensions"
            assert 0 < result["similarity"] <= 1.0, "Similarity should be between 0 and 1"
            print(f"  ✓ embedding_similarity works: similarity = {result['similarity']:.4f}")
        except (AssertionError, TypeError) as e:
            if isinstance(e, TypeError):
                print("  ✗ Not implemented yet (returns None)")
            else:
                print(f"  ✗ Failed: {e}")
    else:
        print("  ℹ Skipped (needs OPENAI_API_KEY)")

    # test exercise 2: find_odd_one_out
    print("\n--- Exercise 2: Find the Odd One Out ---")
    try:
        result = find_odd_one_out([
            "I love playing basketball",
            "Football is an exciting sport",
            "Tennis requires great agility",
            "The stock market crashed today",
        ])
        assert isinstance(result, dict), "Should return a dict"
        assert "odd_one_out" in result, "Should have 'odd_one_out' key"
        assert "odd_index" in result, "Should have 'odd_index' key"
        assert result["odd_index"] == 3, f"Expected index 3, got {result['odd_index']}"
        assert len(result["all_avg_similarities"]) == 4, "Should have 4 similarity scores"
        print(f"  ✓ find_odd_one_out works: '{result['odd_one_out'][:40]}...'")
        print(f"    Avg similarities: {[f'{s:.3f}' for s in result['all_avg_similarities']]}")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    # test exercise 3: faq_matcher
    print("\n--- Exercise 3: FAQ Matcher ---")
    try:
        faqs = [
            ("How do I reset my password?", "Go to Settings > Security > Reset Password."),
            ("What are your business hours?", "We're open Mon-Fri, 9am-5pm."),
            ("How do I contact support?", "Email support@example.com or call 555-0123."),
            ("Where is my order?", "Check your email for tracking info, or visit Orders page."),
        ]
        result = faq_matcher("I forgot my password, how do I change it?", faqs)
        assert isinstance(result, dict), "Should return a dict"
        assert "matched_question" in result, "Should have 'matched_question' key"
        assert "answer" in result, "Should have 'answer' key"
        assert "confidence" in result, "Should have 'confidence' key"
        assert "password" in result["matched_question"].lower(), \
            f"Should match the password FAQ, got: {result['matched_question']}"
        print(f"  ✓ faq_matcher works: matched '{result['matched_question']}'")
        print(f"    Answer: {result['answer']}")
        print(f"    Confidence: {result['confidence']:.4f}")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    # test exercise 4: chromadb_basics
    print("\n--- Exercise 4: ChromaDB Basics ---")
    try:
        docs = [
            "Python is great for data science and machine learning.",
            "JavaScript powers modern web applications.",
            "Docker simplifies application deployment and scaling.",
            "React is a popular frontend framework.",
            "PostgreSQL is a powerful relational database.",
        ]
        result = chromadb_basics(docs, ["web development", "database management"])
        assert isinstance(result, dict), "Should return a dict"
        assert result["num_documents"] == 5, f"Should store 5 docs, got {result['num_documents']}"
        assert len(result["results"]) == 2, f"Should have 2 results, got {len(result['results'])}"
        assert "top_match" in result["results"][0], "Each result should have 'top_match'"
        print(f"  ✓ chromadb_basics works: stored {result['num_documents']} documents")
        for r in result["results"]:
            print(f"    Query: '{r['query']}' → '{r['top_match'][:50]}...'")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    # test exercise 5: filtered_search
    print("\n--- Exercise 5: Filtered Search ---")
    try:
        docs = [
            "Advanced Python decorators and metaclasses.",
            "JavaScript async/await patterns.",
            "Python web development with FastAPI.",
            "React hooks and state management.",
            "Python data analysis with pandas.",
        ]
        metas = [
            {"language": "python", "level": "advanced"},
            {"language": "javascript", "level": "intermediate"},
            {"language": "python", "level": "intermediate"},
            {"language": "javascript", "level": "intermediate"},
            {"language": "python", "level": "beginner"},
        ]
        result = filtered_search(docs, metas, "programming tutorials", "language", "python")
        assert isinstance(result, dict), "Should return a dict"
        assert "filtered_results" in result, "Should have 'filtered_results'"
        assert "unfiltered_results" in result, "Should have 'unfiltered_results'"
        assert result["filtered_count"] <= result["unfiltered_count"], \
            "Filtered results should be <= unfiltered"
        print(f"  ✓ filtered_search works:")
        print(f"    Unfiltered: {result['unfiltered_count']} results")
        print(f"    Filtered (python): {result['filtered_count']} results")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    # test exercise 6: smart_chunker
    print("\n--- Exercise 6: Document Chunking ---")
    try:
        text = (
            "First sentence here. Second sentence follows. "
            "Third sentence now. Fourth one too. Fifth and final."
        )
        # test fixed strategy
        fixed = smart_chunker(text, strategy="fixed", chunk_size=50, overlap=10)
        assert isinstance(fixed, list), "Should return a list"
        assert len(fixed) >= 2, f"Should have at least 2 chunks, got {len(fixed)}"
        assert all(isinstance(c, str) for c in fixed), "All chunks should be strings"

        # test sentence strategy
        sent = smart_chunker(text, strategy="sentences", sentences_per_chunk=2, overlap_sentences=1)
        assert isinstance(sent, list), "Should return a list"
        assert len(sent) >= 2, f"Should have at least 2 chunks, got {len(sent)}"
        assert "First" in sent[0], "First chunk should contain 'First'"

        print(f"  ✓ smart_chunker works:")
        print(f"    Fixed ({len(fixed)} chunks): \"{fixed[0][:40]}...\"")
        print(f"    Sentences ({len(sent)} chunks): \"{sent[0][:40]}...\"")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    # test exercise 7: compare_models
    print("\n--- Exercise 7: Compare Embedding Models ---")
    try:
        pairs = [
            ("I love cats", "Cats are wonderful pets"),
            ("The stock market is up", "How to cook pasta"),
        ]
        result = compare_models(pairs)
        assert isinstance(result, dict), "Should return a dict"
        assert result["model_a_dims"] == 384, f"Model A should be 384 dims, got {result['model_a_dims']}"
        assert result["model_b_dims"] == 768, f"Model B should be 768 dims, got {result['model_b_dims']}"
        assert len(result["comparisons"]) == 2, f"Should have 2 comparisons, got {len(result['comparisons'])}"
        print(f"  ✓ compare_models works:")
        print(f"    {result['model_a']} ({result['model_a_dims']}d) vs {result['model_b']} ({result['model_b_dims']}d)")
        for comp in result["comparisons"]:
            print(f"    \"{comp['text_a'][:25]}\" vs \"{comp['text_b'][:25]}\":")
            print(f"      Model A: {comp['similarity_a']:.4f} | Model B: {comp['similarity_b']:.4f}")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    # test exercise 8: build_product_search
    print("\n--- Exercise 8: Product Search ---")
    try:
        catalog = [
            {"name": "Laptop Pro", "description": "High-performance laptop for developers with 32GB RAM", "category": "electronics", "price": 1299.99},
            {"name": "Python Crash Course", "description": "Learn Python programming from scratch, beginner friendly", "category": "books", "price": 39.99},
            {"name": "Mechanical Keyboard", "description": "RGB mechanical keyboard perfect for programmers", "category": "electronics", "price": 149.99},
            {"name": "Standing Desk", "description": "Adjustable standing desk for healthy work setup", "category": "furniture", "price": 499.99},
            {"name": "AI Textbook", "description": "Comprehensive guide to artificial intelligence and machine learning", "category": "books", "price": 59.99},
            {"name": "Monitor 4K", "description": "Ultra-wide 4K monitor for coding and design", "category": "electronics", "price": 699.99},
        ]

        # test without filter
        result = build_product_search(catalog, "tools for coding", top_k=3)
        assert isinstance(result, dict), "Should return a dict"
        assert result["total_products"] == 6, f"Should have 6 products, got {result['total_products']}"
        assert len(result["results"]) == 3, f"Should have 3 results, got {len(result['results'])}"
        assert "name" in result["results"][0], "Results should have 'name'"
        assert "distance" in result["results"][0], "Results should have 'distance'"

        # test with category filter
        result_filtered = build_product_search(catalog, "tools for coding", category_filter="electronics", top_k=2)
        assert all(r["category"] == "electronics" for r in result_filtered["results"]), \
            "All filtered results should be electronics"

        print(f"  ✓ build_product_search works:")
        print(f"    Query: 'tools for coding' ({result['total_products']} products)")
        for r in result["results"]:
            print(f"    #{result['results'].index(r)+1} {r['name']} (${r['price']}) [{r['category']}] dist={r['distance']:.4f}")
        print(f"    With filter (electronics): {len(result_filtered['results'])} results")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    print("\n" + "=" * 60)
    print("Done! Implement the stubs and re-run to see tests pass.")
    print("Exercise 1 needs OPENAI_API_KEY — all others use local models.")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
