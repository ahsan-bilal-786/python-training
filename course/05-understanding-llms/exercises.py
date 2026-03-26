"""
Module 05 Exercises: Understanding LLMs
========================================

8 exercises covering tokenization, cost estimation, model comparison, and local LLMs:
  - Count tokens in different texts using tiktoken (1)
  - Calculate the cost of processing a document with different models (2)
  - Compare tokenization across different tokenizers (3)
  - Write a function that estimates max context usage (4)
  - Use Ollama to generate responses with different temperatures (5)
  - Build a model comparison function (6)
  - Create a token-aware text splitter (7)
  - Build a simple chat loop with conversation history (8)

Each exercise has:
  - A docstring explaining what to build
  - A function stub for you to fill in
  - Test guidance

Instructions:
  1. Read each docstring carefully
  2. Replace the `pass` with your implementation
  3. Run this file: python exercises.py
  4. Exercises 1-4, 7 run locally; exercises 5-6, 8 need Ollama running

Tips:
  - Review the relevant notebook section if stuck
  - Exercises build on each other — do them in order
  - Exercises marked [OLLAMA] need Ollama running with models pulled
"""

import tiktoken
import json
import time


# ============================================================================
# Exercise 1: Count Tokens in Different Texts
# ============================================================================

def count_tokens(texts, encoding_name="cl100k_base"):
    """
    Count the tokens in each text using tiktoken.

    Steps:
      1. Load the tiktoken encoding by name
      2. For each text, encode it to get token IDs
      3. Return a list of dicts with token stats

    Args:
      texts (list[str]): List of text strings to tokenize
      encoding_name (str): The tiktoken encoding to use (default: cl100k_base)

    Returns:
      list[dict]: Each dict has:
        {
          'text_preview': str (first 50 chars + "..."),
          'word_count': int,
          'token_count': int,
          'tokens_per_word': float (rounded to 2 decimal places)
        }

    Example:
      >>> count_tokens(["Hello, world!", "The quick brown fox"])
      [
        {'text_preview': 'Hello, world!', 'word_count': 2, 'token_count': 4, 'tokens_per_word': 2.0},
        {'text_preview': 'The quick brown fox', 'word_count': 4, 'token_count': 4, 'tokens_per_word': 1.0}
      ]

    Hints:
      - tiktoken.get_encoding(encoding_name) loads the tokenizer
      - enc.encode(text) returns a list of token IDs
      - len(text.split()) gives a rough word count
    """
    pass


# ============================================================================
# Exercise 2: Calculate Processing Cost for Different Models
# ============================================================================

def calculate_cost(text, response_tokens=500):
    """
    Estimate the cost of processing a text with various LLM APIs.

    Steps:
      1. Count input tokens using tiktoken (cl100k_base encoding)
      2. For each model, calculate: input_cost + output_cost
         - Input cost = (input_tokens / 1_000_000) * input_price_per_million
         - Output cost = (response_tokens / 1_000_000) * output_price_per_million
      3. Return results sorted by total cost (cheapest first)

    Use these prices (per million tokens):
      - GPT-4o:           input=$2.50,  output=$10.00
      - GPT-4o-mini:      input=$0.15,  output=$0.60
      - Claude 3.5 Sonnet: input=$3.00,  output=$15.00
      - Claude 3 Haiku:   input=$0.25,  output=$1.25
      - Gemini 1.5 Flash: input=$0.075, output=$0.30

    Args:
      text (str): The input text to process
      response_tokens (int): Expected number of output tokens (default 500)

    Returns:
      list[dict]: Each dict has:
        {
          'model': str,
          'input_tokens': int,
          'output_tokens': int,
          'input_cost': float,
          'output_cost': float,
          'total_cost': float
        }
      Sorted by total_cost ascending.

    Example:
      >>> costs = calculate_cost("Short text", response_tokens=100)
      >>> costs[0]['model']  # cheapest model
      'Gemini 1.5 Flash'

    Hints:
      - Use tiktoken to count input tokens
      - Multiply carefully: tokens / 1_000_000 * price_per_million
      - sorted(results, key=lambda x: x['total_cost']) sorts by cost
    """
    pass


# ============================================================================
# Exercise 3: Compare Tokenization Across Encodings
# ============================================================================

def compare_tokenizers(text):
    """
    Show how the same text is tokenized differently by different encodings.

    Steps:
      1. Encode the text with cl100k_base (GPT-4) and o200k_base (GPT-4o)
      2. For each encoding, decode individual tokens to show the breakdown
      3. Return a dict comparing both tokenizations

    Args:
      text (str): The text to tokenize

    Returns:
      dict with:
        {
          'text': str,
          'cl100k_base': {
            'token_count': int,
            'token_ids': list[int],
            'token_strings': list[str]  (each token ID decoded separately)
          },
          'o200k_base': {
            'token_count': int,
            'token_ids': list[int],
            'token_strings': list[str]
          },
          'difference': int  (cl100k count - o200k count)
        }

    Example:
      >>> result = compare_tokenizers("Hello, world!")
      >>> result['cl100k_base']['token_count']
      4
      >>> result['difference']  # positive means cl100k uses more tokens
      0

    Hints:
      - tiktoken.get_encoding("cl100k_base") for GPT-4
      - tiktoken.get_encoding("o200k_base") for GPT-4o
      - enc.decode([single_token_id]) decodes one token
    """
    pass


# ============================================================================
# Exercise 4: Estimate Maximum Context Usage
# ============================================================================

def estimate_context_usage(prompt, model_name="gpt-4", max_response_tokens=1000):
    """
    Estimate how much of a model's context window a prompt will use.

    Steps:
      1. Count tokens in the prompt
      2. Look up the model's context window size
      3. Calculate: prompt_tokens + max_response_tokens vs context_limit
      4. Return usage statistics

    Use these context window sizes:
      - gpt-3.5-turbo: 16,384
      - gpt-4: 128,000
      - gpt-4o: 128,000
      - claude-3.5-sonnet: 200,000
      - gemini-1.5-pro: 1,000,000
      - llama-3.2-1b: 128,000

    Args:
      prompt (str): The prompt to analyze
      model_name (str): Name of the model (default: "gpt-4")
      max_response_tokens (int): Reserved tokens for response (default: 1000)

    Returns:
      dict with:
        {
          'model': str,
          'context_limit': int,
          'prompt_tokens': int,
          'reserved_for_response': int,
          'total_used': int,
          'remaining': int,
          'usage_percent': float (rounded to 1 decimal),
          'fits': bool (True if total_used <= context_limit)
        }

    Example:
      >>> result = estimate_context_usage("Hello!", model_name="gpt-4")
      >>> result['fits']
      True
      >>> result['usage_percent'] < 1.0
      True

    Hints:
      - Use a dictionary to map model names to context limits
      - total_used = prompt_tokens + reserved_for_response
      - usage_percent = (total_used / context_limit) * 100
    """
    pass


# ============================================================================
# Exercise 5: Generate Responses with Different Temperatures
# ============================================================================

def temperature_experiment(model, prompt, temperatures=None, max_tokens=100):
    """
    Send the same prompt to Ollama at different temperatures and compare.

    Steps:
      1. For each temperature, call Ollama's /api/generate endpoint
      2. Record the response and timing for each
      3. Return all results for comparison

    Args:
      model (str): Ollama model name (e.g., "llama3.2:1b")
      prompt (str): The prompt to send
      temperatures (list[float]): Temperatures to test (default: [0.0, 0.5, 1.0, 1.5])
      max_tokens (int): Max tokens per response (default: 100)

    Returns:
      list[dict]: Each dict has:
        {
          'temperature': float,
          'response': str,
          'elapsed_seconds': float,
          'token_count': int
        }

    Example:
      >>> results = temperature_experiment("llama3.2:1b", "Tell me a joke")
      >>> len(results)
      4
      >>> results[0]['temperature']
      0.0

    Hints:
      - Use httpx.post() to call http://localhost:11434/api/generate
      - Set "stream": False and "options": {"temperature": temp, "num_predict": max_tokens}
      - time.time() before and after the request measures elapsed time
      - response.json()["eval_count"] gives token count

    [OLLAMA] This exercise requires Ollama running with the specified model.
    """
    pass


# ============================================================================
# Exercise 6: Build a Model Comparison Function
# ============================================================================

def compare_models(prompt, models, temperature=0.7, max_tokens=200):
    """
    Send the same prompt to multiple Ollama models and compare results.

    Steps:
      1. For each model, send the prompt via Ollama's /api/generate
      2. Collect response text, timing, and token count
      3. Rank models by response speed (tokens per second)
      4. Return results sorted by speed (fastest first)

    Args:
      prompt (str): The prompt to send to all models
      models (list[str]): List of Ollama model names
      temperature (float): Temperature for all models (default: 0.7)
      max_tokens (int): Max tokens per response (default: 200)

    Returns:
      list[dict]: Each dict has:
        {
          'model': str,
          'response': str,
          'elapsed_seconds': float,
          'token_count': int,
          'tokens_per_second': float (rounded to 1 decimal),
          'speed_rank': int (1 = fastest)
        }
      Sorted by tokens_per_second descending.

    Example:
      >>> results = compare_models("What is AI?", ["llama3.2:1b", "llama3.2:3b"])
      >>> results[0]['speed_rank']
      1

    Hints:
      - Reuse the pattern from Exercise 5 for calling Ollama
      - tokens_per_second = token_count / elapsed_seconds
      - Sort by tokens_per_second descending, then assign speed_rank

    [OLLAMA] This exercise requires Ollama running with the specified models.
    """
    pass


# ============================================================================
# Exercise 7: Create a Token-Aware Text Splitter
# ============================================================================

def split_text_by_tokens(text, max_tokens=500, overlap_tokens=50,
                         encoding_name="cl100k_base"):
    """
    Split text into chunks that respect a maximum token count.

    This is essential for RAG (Retrieval-Augmented Generation) and
    processing documents that exceed a model's context window.

    Steps:
      1. Encode the entire text into token IDs
      2. Split the token IDs into chunks of max_tokens size
      3. Each chunk should overlap with the previous one by overlap_tokens
      4. Decode each chunk back into text
      5. Return the chunks with metadata

    Args:
      text (str): The text to split
      max_tokens (int): Maximum tokens per chunk (default: 500)
      overlap_tokens (int): Number of overlapping tokens between chunks (default: 50)
      encoding_name (str): Tiktoken encoding to use (default: cl100k_base)

    Returns:
      list[dict]: Each dict has:
        {
          'chunk_index': int (0-based),
          'text': str (the decoded chunk text),
          'token_count': int,
          'start_token': int (index of first token in original),
          'end_token': int (index of last token in original, exclusive)
        }

    Example:
      >>> chunks = split_text_by_tokens("word " * 1000, max_tokens=100, overlap_tokens=10)
      >>> all(c['token_count'] <= 100 for c in chunks)
      True
      >>> chunks[1]['start_token'] < chunks[0]['end_token']  # overlap exists
      True

    Hints:
      - Encode the full text once, then slice the token ID list
      - Step size = max_tokens - overlap_tokens
      - range(0, total_tokens, step) gives chunk start positions
      - enc.decode(token_ids[start:end]) decodes a chunk
    """
    pass


# ============================================================================
# Exercise 8: Build a Simple Chat Loop with Conversation History
# ============================================================================

def chat_session(model, system_prompt="You are a helpful assistant.", max_turns=5):
    """
    Build an interactive chat session with conversation history.

    Steps:
      1. Initialize conversation with system prompt
      2. Loop for max_turns:
         a. Get user input (use input() function)
         b. If user types 'quit' or 'exit', end the session
         c. Add user message to conversation history
         d. Send full history to Ollama's /api/chat endpoint
         e. Add assistant response to conversation history
         f. Display the response with timing info
      3. Return the full conversation log

    Args:
      model (str): Ollama model name (e.g., "llama3.2:1b")
      system_prompt (str): System message to set the assistant's behavior
      max_turns (int): Maximum number of conversation turns (default: 5)

    Returns:
      list[dict]: Conversation history (list of message dicts with
        'role' and 'content' keys, plus timing metadata)

    Example:
      >>> # This is interactive — it will prompt for user input
      >>> history = chat_session("llama3.2:1b", max_turns=3)
      # Type messages and get responses, type 'quit' to exit

    Hints:
      - messages = [{"role": "system", "content": system_prompt}]
      - user_input = input("You: ")
      - Append {"role": "user", "content": user_input} to messages
      - POST to http://localhost:11434/api/chat with the full messages list
      - Append {"role": "assistant", "content": response} to messages

    [OLLAMA] This exercise requires Ollama running with the specified model.
    """
    pass


# ============================================================================
# Test Runner
# ============================================================================

def run_tests():
    """Run basic tests for exercises that don't require Ollama."""

    print("=" * 60)
    print("Module 05 Exercise Tests")
    print("=" * 60)

    # test exercise 1: count_tokens
    print("\n--- Exercise 1: Count Tokens ---")
    try:
        texts = [
            "Hello, world!",
            "The quick brown fox jumps over the lazy dog.",
            "def fibonacci(n): return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)",
        ]
        result = count_tokens(texts)
        assert isinstance(result, list), "Should return a list"
        assert len(result) == 3, "Should have one result per text"
        assert all("token_count" in r for r in result), "Each result needs token_count"
        assert all("tokens_per_word" in r for r in result), "Each result needs tokens_per_word"
        assert all(r["token_count"] > 0 for r in result), "Token count should be positive"
        print("  ✓ count_tokens works:")
        for r in result:
            print(f"    {r['text_preview']:<40} {r['token_count']} tokens ({r['tokens_per_word']:.2f} tok/word)")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    # test exercise 2: calculate_cost
    print("\n--- Exercise 2: Calculate Processing Cost ---")
    try:
        text = "This is a sample document. " * 100
        costs = calculate_cost(text, response_tokens=500)
        assert isinstance(costs, list), "Should return a list"
        assert len(costs) == 5, "Should have 5 models"
        assert all("total_cost" in c for c in costs), "Each result needs total_cost"
        assert costs[0]["total_cost"] <= costs[-1]["total_cost"], "Should be sorted cheapest first"
        print("  ✓ calculate_cost works:")
        for c in costs:
            print(f"    {c['model']:<25} ${c['total_cost']:.6f}")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    # test exercise 3: compare_tokenizers
    print("\n--- Exercise 3: Compare Tokenizers ---")
    try:
        result = compare_tokenizers("Hello, world! This is tokenization.")
        assert isinstance(result, dict), "Should return a dict"
        assert "cl100k_base" in result, "Should have cl100k_base key"
        assert "o200k_base" in result, "Should have o200k_base key"
        assert "difference" in result, "Should have difference key"
        assert isinstance(result["cl100k_base"]["token_strings"], list), "token_strings should be a list"
        print(f"  ✓ compare_tokenizers works:")
        print(f"    cl100k_base: {result['cl100k_base']['token_count']} tokens → {result['cl100k_base']['token_strings']}")
        print(f"    o200k_base:  {result['o200k_base']['token_count']} tokens → {result['o200k_base']['token_strings']}")
        print(f"    Difference:  {result['difference']} tokens")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    # test exercise 4: estimate_context_usage
    print("\n--- Exercise 4: Estimate Context Usage ---")
    try:
        short_result = estimate_context_usage("Hello!", model_name="gpt-4")
        assert isinstance(short_result, dict), "Should return a dict"
        assert short_result["fits"] is True, "Short prompt should fit"
        assert short_result["usage_percent"] < 1.0, "Short prompt uses <1% of context"
        assert short_result["context_limit"] == 128_000, "GPT-4 context is 128K"

        long_text = "word " * 200_000
        long_result = estimate_context_usage(long_text, model_name="gpt-3.5-turbo")
        assert long_result["fits"] is False, "Very long text should not fit in GPT-3.5"

        print(f"  ✓ estimate_context_usage works:")
        print(f"    'Hello!' on GPT-4: {short_result['usage_percent']}% used, fits={short_result['fits']}")
        print(f"    Long text on GPT-3.5: {long_result['usage_percent']}% used, fits={long_result['fits']}")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    # exercises 5-6: require Ollama
    print("\n--- Exercises 5-6: Ollama Model Experiments ---")
    print("  ℹ These exercises require Ollama running with models pulled.")
    print("  Run them individually after starting Ollama:")
    print("    Exercise 5: temperature_experiment('llama3.2:1b', 'Tell me a joke')")
    print("    Exercise 6: compare_models('What is AI?', ['llama3.2:1b', 'llama3.2:3b'])")

    # test exercise 7: split_text_by_tokens
    print("\n--- Exercise 7: Token-Aware Text Splitter ---")
    try:
        long_text = "The quick brown fox jumps over the lazy dog. " * 100
        chunks = split_text_by_tokens(long_text, max_tokens=100, overlap_tokens=10)
        assert isinstance(chunks, list), "Should return a list"
        assert len(chunks) > 1, "Long text should produce multiple chunks"
        assert all(c["token_count"] <= 100 for c in chunks), "No chunk should exceed max_tokens"
        assert all("chunk_index" in c for c in chunks), "Each chunk needs chunk_index"
        assert all("text" in c for c in chunks), "Each chunk needs text"

        if len(chunks) > 1:
            assert chunks[1]["start_token"] < chunks[0]["end_token"], "Chunks should overlap"

        print(f"  ✓ split_text_by_tokens works:")
        print(f"    Input: {len(long_text)} chars")
        print(f"    Output: {len(chunks)} chunks")
        for c in chunks[:3]:
            print(f"    Chunk {c['chunk_index']}: {c['token_count']} tokens (tokens {c['start_token']}-{c['end_token']})")
        if len(chunks) > 3:
            print(f"    ... and {len(chunks) - 3} more chunks")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    # exercise 8: interactive — just print guidance
    print("\n--- Exercise 8: Chat Session ---")
    print("  ℹ This exercise is interactive (uses input()).")
    print("  Run it directly:")
    print("    chat_session('llama3.2:1b', max_turns=3)")

    print("\n" + "=" * 60)
    print("Done! Implement the stubs and re-run to see tests pass.")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
