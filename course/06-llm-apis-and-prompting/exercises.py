"""
Module 06 Exercises: LLM APIs & Prompt Engineering
===================================================

10 exercises covering API calls, prompt engineering, structured output, and a mini-project:
  - Make an API call and extract the response (1)
  - Build a multi-turn conversation manager (2)
  - Compare responses from OpenAI and Anthropic (3)
  - Write effective few-shot prompts (4)
  - Implement chain-of-thought prompting (5)
  - Extract structured data using JSON mode (6)
  - Define Pydantic models for LLM output (7)
  - Build a prompt template system (8)
  - Implement function calling (9)
  - Build a specialized chatbot — mini-project (10)

Each exercise has:
  - A docstring explaining what to build
  - A function stub for you to fill in
  - Test guidance

Instructions:
  1. Read each docstring carefully
  2. Replace the `pass` with your implementation
  3. Run this file: python exercises.py
  4. Exercises 1-2, 6-8 need OPENAI_API_KEY in your .env
  5. Exercise 3 needs both OPENAI_API_KEY and ANTHROPIC_API_KEY
  6. Exercise 10 needs at least one API key

Tips:
  - Review the relevant notebook section if stuck
  - Exercises build on each other — do them in order
  - Use temperature=0 for deterministic/testable output
"""

import os
import json
from dotenv import load_dotenv

load_dotenv()


# ============================================================================
# Exercise 1: Make an API Call and Extract the Response
# ============================================================================

def basic_api_call(prompt, model="gpt-4o-mini"):
    """
    Make a basic OpenAI API call and return a structured result.

    Steps:
      1. Create an OpenAI client (use OPENAI_API_KEY from environment)
      2. Call client.chat.completions.create() with the given prompt
      3. Extract and return useful information from the response

    Args:
      prompt (str): The user message to send
      model (str): The model to use (default: gpt-4o-mini)

    Returns:
      dict with:
        {
          'text': str (the response text),
          'model': str (model that responded),
          'prompt_tokens': int,
          'completion_tokens': int,
          'total_tokens': int,
          'finish_reason': str ('stop', 'length', etc.)
        }

    Example:
      >>> result = basic_api_call("What is 2 + 2?")
      >>> result['finish_reason']
      'stop'
      >>> isinstance(result['text'], str)
      True

    Hints:
      - from openai import OpenAI
      - client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
      - response.choices[0].message.content for the text
      - response.usage.prompt_tokens for token counts
    """
    pass


# ============================================================================
# Exercise 2: Build a Multi-Turn Conversation Manager
# ============================================================================

class ConversationManager:
    """
    Manage a multi-turn conversation with an LLM.

    The model has no memory between calls — you must send the entire
    conversation history with each request.

    Steps:
      1. Initialize with a system prompt and empty message list
      2. The send() method adds the user message, calls the API,
         adds the assistant response, and returns the text
      3. The history property returns all messages
      4. The reset() method clears the conversation (keeps system prompt)
      5. Track total tokens used across all calls

    Args:
      system_prompt (str): The system message that sets behavior
      model (str): Model to use (default: gpt-4o-mini)

    Example:
      >>> convo = ConversationManager("You are a helpful assistant.")
      >>> reply = convo.send("Hello!")
      >>> isinstance(reply, str)
      True
      >>> len(convo.history) == 3  # system + user + assistant
      True
      >>> convo.total_tokens > 0
      True
      >>> convo.reset()
      >>> len(convo.history) == 1  # just system prompt
      True

    Hints:
      - Store messages as a list of dicts: [{"role": "...", "content": "..."}]
      - messages list starts with the system prompt
      - After each API call, append both the user message AND the assistant response
      - Track total_tokens by summing response.usage.total_tokens
    """

    def __init__(self, system_prompt, model="gpt-4o-mini"):
        pass

    def send(self, user_message):
        """Send a message and return the assistant's response text."""
        pass

    @property
    def history(self):
        """Return the full conversation history as a list of message dicts."""
        pass

    @property
    def total_tokens(self):
        """Return total tokens used across all API calls."""
        pass

    def reset(self):
        """Clear conversation history, keeping the system prompt."""
        pass


# ============================================================================
# Exercise 3: Compare Responses from OpenAI and Anthropic
# ============================================================================

def compare_providers(prompt, system=None):
    """
    Send the same prompt to OpenAI and Anthropic and compare results.

    Steps:
      1. Create both clients (OpenAI and Anthropic)
      2. Send the prompt to GPT-4o-mini (OpenAI) and Claude Sonnet (Anthropic)
      3. Time each request
      4. Return a comparison dict

    Args:
      prompt (str): The user message to send to both
      system (str): Optional system prompt

    Returns:
      dict with:
        {
          'openai': {
            'model': str,
            'text': str,
            'input_tokens': int,
            'output_tokens': int,
            'elapsed_seconds': float,
          },
          'anthropic': {
            'model': str,
            'text': str,
            'input_tokens': int,
            'output_tokens': int,
            'elapsed_seconds': float,
          },
        }

    Example:
      >>> result = compare_providers("What is Python?", system="Be concise.")
      >>> 'openai' in result and 'anthropic' in result
      True
      >>> isinstance(result['openai']['text'], str)
      True

    Hints:
      - OpenAI: system prompt goes in messages list
      - Anthropic: system prompt is a separate parameter
      - Anthropic: max_tokens is required
      - Anthropic: response.content[0].text for the text
      - Anthropic: response.usage.input_tokens (not prompt_tokens)
      - Use time.time() before and after each call
    """
    pass


# ============================================================================
# Exercise 4: Write Effective Few-Shot Prompts
# ============================================================================

def few_shot_classifier(text, categories, examples):
    """
    Classify text using few-shot prompting.

    Steps:
      1. Build a few-shot prompt with the provided examples
      2. Include the categories in the prompt
      3. Ask the model to classify the new text
      4. Return ONLY the category name (strip whitespace)

    Args:
      text (str): The text to classify
      categories (list[str]): Valid category names
      examples (list[tuple[str, str]]): List of (text, category) examples

    Returns:
      str: The predicted category name (must be one of the categories)

    Example:
      >>> result = few_shot_classifier(
      ...     text="I was charged twice for my order",
      ...     categories=["billing", "technical", "account", "general"],
      ...     examples=[
      ...         ("My app keeps crashing", "technical"),
      ...         ("I need a refund", "billing"),
      ...         ("How do I change my password?", "account"),
      ...     ],
      ... )
      >>> result in ["billing", "technical", "account", "general"]
      True

    Hints:
      - Build the prompt with examples in "text → category" format
      - Tell the model to respond with ONLY the category name
      - Use temperature=0 for consistent classification
      - Strip the response to remove whitespace
    """
    pass


# ============================================================================
# Exercise 5: Implement Chain-of-Thought Prompting
# ============================================================================

def chain_of_thought_solve(problem):
    """
    Solve a problem using chain-of-thought prompting.

    Steps:
      1. Send the problem with "Let's think step by step" appended
      2. Capture the full reasoning chain
      3. Extract just the final answer from the reasoning
      4. Return both the reasoning and the answer

    Args:
      problem (str): The problem to solve (math, logic, etc.)

    Returns:
      dict with:
        {
          'reasoning': str (the full step-by-step reasoning),
          'answer': str (the final answer extracted from the reasoning),
        }

    Example:
      >>> result = chain_of_thought_solve(
      ...     "If a shirt costs $25 and is on sale for 20% off, what is the sale price?"
      ... )
      >>> 'reasoning' in result and 'answer' in result
      True
      >>> len(result['reasoning']) > len(result['answer'])
      True

    Hints:
      - Append "Let's think step by step." to the problem
      - Use a second API call to extract just the final answer from the reasoning
      - Or parse the last line of the reasoning for the answer
      - Use temperature=0 for deterministic results
    """
    pass


# ============================================================================
# Exercise 6: Extract Structured Data Using JSON Mode
# ============================================================================

def extract_json(text, fields):
    """
    Extract structured data from text using OpenAI's JSON mode.

    Steps:
      1. Build a prompt asking the model to extract the specified fields
      2. Use response_format={"type": "json_object"} for guaranteed JSON
      3. Parse the JSON response
      4. Validate that all requested fields are present

    Args:
      text (str): The unstructured text to extract from
      fields (dict): Field names mapped to descriptions.
        Example: {"name": "Person's name", "age": "Person's age as integer"}

    Returns:
      dict: The extracted data as a Python dictionary

    Example:
      >>> data = extract_json(
      ...     "Hi, I'm Alice, 30 years old, living in New York.",
      ...     {"name": "Person's name", "age": "Age as integer", "city": "City of residence"},
      ... )
      >>> data['name']
      'Alice'
      >>> isinstance(data['age'], int)
      True

    Hints:
      - Build the schema description from the fields dict
      - Must mention "JSON" in the system or user message for JSON mode
      - response_format={"type": "json_object"} in the API call
      - json.loads(response.choices[0].message.content) to parse
      - Use temperature=0 for consistent extraction
    """
    pass


# ============================================================================
# Exercise 7: Define Pydantic Models for LLM Output
# ============================================================================

def extract_with_pydantic(text):
    """
    Extract a product review analysis using Pydantic validation.

    Steps:
      1. Define a Pydantic model with these fields:
         - product_name: str
         - rating: int (1-5)
         - pros: list[str]
         - cons: list[str]
         - recommendation: bool (would they recommend it?)
         - summary: str (one-sentence summary)
      2. Generate the JSON schema from the Pydantic model
      3. Send it to the API with JSON mode
      4. Validate the response with the Pydantic model
      5. Return the validated Pydantic object

    Args:
      text (str): A product review to analyze

    Returns:
      A Pydantic model instance with the extracted fields (the exact class
      is up to you — the test checks for attribute access).

    Example:
      >>> review = "The Sony WH-1000XM5 headphones are amazing! Great sound, \
      ...           excellent noise canceling. Battery could be better. 4/5, \
      ...           would definitely recommend."
      >>> result = extract_with_pydantic(review)
      >>> hasattr(result, 'product_name')
      True
      >>> 1 <= result.rating <= 5
      True
      >>> isinstance(result.pros, list)
      True

    Hints:
      - from pydantic import BaseModel, Field
      - Use Field(ge=1, le=5) to constrain the rating range
      - model.model_json_schema() generates the JSON schema
      - model.model_validate_json(json_string) parses + validates
    """
    pass


# ============================================================================
# Exercise 8: Build a Prompt Template System
# ============================================================================

class SimplePromptTemplate:
    """
    A reusable prompt template with variable substitution and validation.

    Steps:
      1. Store the template string and default values
      2. format() fills in variables (merging defaults with provided values)
      3. Raise KeyError if a required variable is missing
      4. list_variables() returns all variable names in the template

    Args:
      template (str): Template string with {variable} placeholders
      defaults (dict): Default values for optional variables

    Example:
      >>> tmpl = SimplePromptTemplate(
      ...     "Translate from {source} to {target}: {text}",
      ...     defaults={"source": "English"},
      ... )
      >>> tmpl.list_variables()
      ['source', 'target', 'text']
      >>> prompt = tmpl.format(target="French", text="Hello world")
      >>> "English" in prompt  # uses default for source
      True
      >>> "French" in prompt
      True

    Hints:
      - Use str.format(**kwargs) for substitution
      - Use string.Formatter().parse(template) to find variable names
      - Merge defaults with kwargs: {**self.defaults, **kwargs}
    """

    def __init__(self, template, defaults=None):
        pass

    def format(self, **kwargs):
        """Fill in template variables and return the prompt string."""
        pass

    def list_variables(self):
        """Return a list of all variable names in the template."""
        pass


# ============================================================================
# Exercise 9: Implement Function Calling
# ============================================================================

def function_calling_demo(user_message):
    """
    Implement an OpenAI function calling flow.

    Steps:
      1. Define two tools:
         - get_weather(city: str, unit: str = "celsius") → weather info
         - search_products(query: str, max_price: float) → product list
      2. Send the user message with the tools available
      3. If the model calls a function, simulate executing it
      4. Send the result back and get the final response
      5. Return the full interaction log

    Args:
      user_message (str): The user's message (e.g., "What's the weather in Tokyo?")

    Returns:
      dict with:
        {
          'user_message': str,
          'tool_called': str or None (name of the tool called, if any),
          'tool_args': dict or None (arguments passed to the tool),
          'tool_result': str or None (simulated function result),
          'final_response': str (the model's final natural language response),
        }

    Example:
      >>> result = function_calling_demo("What's the weather in Paris?")
      >>> result['tool_called']
      'get_weather'
      >>> 'Paris' in str(result['tool_args'])
      True

    Hints:
      - Define tools as a list of dicts with type, function, name, parameters
      - Check response.choices[0].message.tool_calls for function calls
      - Simulate functions with hardcoded return values
      - Send tool results back as role="tool" messages
      - The model then generates a natural language final response
    """
    pass


# ============================================================================
# Exercise 10: Build a Specialized Chatbot (Mini-Project)
# ============================================================================

class SpecializedChatbot:
    """
    Build a specialized chatbot with personality, memory, and cost tracking.

    This is the module's mini-project. Build a chatbot that:
      1. Has a configurable persona via system prompt
      2. Maintains conversation history
      3. Can switch between OpenAI and Anthropic backends
      4. Tracks token usage and estimated cost per conversation
      5. Handles errors gracefully

    Args:
      name (str): The chatbot's name
      specialty (str): What the chatbot specializes in (e.g., "Python programming")
      provider (str): "openai" or "anthropic"

    Methods to implement:
      - chat(message) → str: Send a message and get a response
      - get_stats() → dict: Return usage statistics
      - reset() → None: Clear conversation history
      - export_conversation() → list[dict]: Export the conversation log

    Example:
      >>> bot = SpecializedChatbot(
      ...     name="PyBot",
      ...     specialty="Python programming",
      ...     provider="openai",
      ... )
      >>> reply = bot.chat("How do I read a file?")
      >>> isinstance(reply, str)
      True
      >>> stats = bot.get_stats()
      >>> stats['message_count'] >= 2
      True
      >>> stats['total_tokens'] > 0
      True
      >>> bot.reset()
      >>> bot.get_stats()['message_count'] == 0
      True

    Hints:
      - Build a system prompt from the name and specialty
      - Use the unified interface pattern from Notebook 02
      - Track tokens: input_tokens, output_tokens, total_tokens
      - Estimate cost using the pricing dict from Notebook 01
      - For Anthropic: system prompt is a separate parameter
      - Handle API errors with try/except
    """

    def __init__(self, name, specialty, provider="openai"):
        pass

    def chat(self, message):
        """Send a message and return the chatbot's response."""
        pass

    def get_stats(self):
        """Return usage statistics as a dict.

        Returns:
          dict with:
            {
              'name': str,
              'specialty': str,
              'provider': str,
              'message_count': int (user + assistant messages, not system),
              'total_input_tokens': int,
              'total_output_tokens': int,
              'total_tokens': int,
              'estimated_cost': float,
              'num_requests': int,
            }
        """
        pass

    def reset(self):
        """Clear conversation history (keep system prompt config)."""
        pass

    def export_conversation(self):
        """Export the conversation as a list of message dicts."""
        pass


# ============================================================================
# Test Runner
# ============================================================================

def run_tests():
    """Run basic tests for all exercises."""

    print("=" * 60)
    print("Module 06 Exercise Tests")
    print("=" * 60)

    has_openai_key = bool(os.getenv("OPENAI_API_KEY"))
    has_anthropic_key = bool(os.getenv("ANTHROPIC_API_KEY"))

    if not has_openai_key:
        print("\n⚠ OPENAI_API_KEY not found — most tests will be skipped.")
        print("  Set it in course/.env to run the full test suite.")

    # test exercise 1: basic_api_call
    print("\n--- Exercise 1: Basic API Call ---")
    if has_openai_key:
        try:
            result = basic_api_call("What is 2 + 2? Reply with just the number.")
            assert isinstance(result, dict), "Should return a dict"
            assert "text" in result, "Dict should have 'text' key"
            assert "prompt_tokens" in result, "Dict should have 'prompt_tokens' key"
            assert "completion_tokens" in result, "Dict should have 'completion_tokens' key"
            assert result["finish_reason"] == "stop", "Finish reason should be 'stop'"
            print(f"  ✓ basic_api_call works: {result['text'][:50]}")
            print(f"    Tokens: {result['prompt_tokens']} in / {result['completion_tokens']} out")
        except (AssertionError, TypeError) as e:
            if isinstance(e, TypeError):
                print("  ✗ Not implemented yet (returns None)")
            else:
                print(f"  ✗ Failed: {e}")
    else:
        print("  ℹ Skipped (needs OPENAI_API_KEY)")

    # test exercise 2: ConversationManager
    print("\n--- Exercise 2: Conversation Manager ---")
    if has_openai_key:
        try:
            convo = ConversationManager("You are a helpful assistant. Be very brief.")
            assert convo.history is not None, "history should not be None"
            assert len(convo.history) == 1, "Should start with 1 message (system)"
            reply = convo.send("Say hello in one word.")
            assert isinstance(reply, str), "send() should return a string"
            assert len(convo.history) == 3, "Should have 3 messages after one exchange"
            assert convo.total_tokens > 0, "Should track token usage"
            convo.reset()
            assert len(convo.history) == 1, "reset() should keep only system prompt"
            print(f"  ✓ ConversationManager works: {reply[:50]}")
        except (AssertionError, TypeError, AttributeError) as e:
            if isinstance(e, (TypeError, AttributeError)):
                print("  ✗ Not implemented yet")
            else:
                print(f"  ✗ Failed: {e}")
    else:
        print("  ℹ Skipped (needs OPENAI_API_KEY)")

    # test exercise 3: compare_providers
    print("\n--- Exercise 3: Compare Providers ---")
    if has_openai_key and has_anthropic_key:
        try:
            result = compare_providers("What is Python?", system="Answer in one sentence.")
            assert isinstance(result, dict), "Should return a dict"
            assert "openai" in result, "Should have 'openai' key"
            assert "anthropic" in result, "Should have 'anthropic' key"
            assert isinstance(result["openai"]["text"], str), "OpenAI text should be string"
            assert isinstance(result["anthropic"]["text"], str), "Anthropic text should be string"
            print(f"  ✓ compare_providers works:")
            print(f"    OpenAI ({result['openai']['elapsed_seconds']:.1f}s): {result['openai']['text'][:60]}...")
            print(f"    Claude ({result['anthropic']['elapsed_seconds']:.1f}s): {result['anthropic']['text'][:60]}...")
        except (AssertionError, TypeError) as e:
            if isinstance(e, TypeError):
                print("  ✗ Not implemented yet (returns None)")
            else:
                print(f"  ✗ Failed: {e}")
    else:
        print("  ℹ Skipped (needs both OPENAI_API_KEY and ANTHROPIC_API_KEY)")

    # test exercise 4: few_shot_classifier
    print("\n--- Exercise 4: Few-Shot Classifier ---")
    if has_openai_key:
        try:
            categories = ["billing", "technical", "account", "general"]
            examples = [
                ("My app keeps crashing", "technical"),
                ("I need a refund", "billing"),
                ("How do I reset my password?", "account"),
                ("What are your hours?", "general"),
            ]
            result = few_shot_classifier("I was charged twice", categories, examples)
            assert isinstance(result, str), "Should return a string"
            assert result.strip().lower() in [c.lower() for c in categories], \
                f"Should be one of {categories}, got '{result}'"
            print(f"  ✓ few_shot_classifier works: 'I was charged twice' → {result}")
        except (AssertionError, TypeError) as e:
            if isinstance(e, TypeError):
                print("  ✗ Not implemented yet (returns None)")
            else:
                print(f"  ✗ Failed: {e}")
    else:
        print("  ℹ Skipped (needs OPENAI_API_KEY)")

    # test exercise 5: chain_of_thought_solve
    print("\n--- Exercise 5: Chain-of-Thought ---")
    if has_openai_key:
        try:
            result = chain_of_thought_solve(
                "If a shirt costs $25 and is on sale for 20% off, what is the sale price?"
            )
            assert isinstance(result, dict), "Should return a dict"
            assert "reasoning" in result, "Should have 'reasoning' key"
            assert "answer" in result, "Should have 'answer' key"
            assert len(result["reasoning"]) > 20, "Reasoning should be substantial"
            print(f"  ✓ chain_of_thought_solve works:")
            print(f"    Reasoning: {result['reasoning'][:80]}...")
            print(f"    Answer: {result['answer']}")
        except (AssertionError, TypeError) as e:
            if isinstance(e, TypeError):
                print("  ✗ Not implemented yet (returns None)")
            else:
                print(f"  ✗ Failed: {e}")
    else:
        print("  ℹ Skipped (needs OPENAI_API_KEY)")

    # test exercise 6: extract_json
    print("\n--- Exercise 6: JSON Extraction ---")
    if has_openai_key:
        try:
            data = extract_json(
                "Hi, I'm Alice, 30 years old, and I live in New York.",
                {"name": "Person's full name", "age": "Age as integer", "city": "City"},
            )
            assert isinstance(data, dict), "Should return a dict"
            assert "name" in data, "Should have 'name' key"
            assert "age" in data, "Should have 'age' key"
            assert "city" in data, "Should have 'city' key"
            print(f"  ✓ extract_json works: {data}")
        except (AssertionError, TypeError) as e:
            if isinstance(e, TypeError):
                print("  ✗ Not implemented yet (returns None)")
            else:
                print(f"  ✗ Failed: {e}")
    else:
        print("  ℹ Skipped (needs OPENAI_API_KEY)")

    # test exercise 7: extract_with_pydantic
    print("\n--- Exercise 7: Pydantic Extraction ---")
    if has_openai_key:
        try:
            review = ("The Sony WH-1000XM5 headphones are amazing! Great sound quality "
                       "and excellent noise canceling. Battery could be better though. "
                       "4 out of 5, would definitely recommend to anyone.")
            result = extract_with_pydantic(review)
            assert result is not None, "Should return a Pydantic model"
            assert hasattr(result, "product_name"), "Should have product_name"
            assert hasattr(result, "rating"), "Should have rating"
            assert hasattr(result, "pros"), "Should have pros"
            assert hasattr(result, "cons"), "Should have cons"
            assert hasattr(result, "recommendation"), "Should have recommendation"
            assert 1 <= result.rating <= 5, "Rating should be 1-5"
            print(f"  ✓ extract_with_pydantic works:")
            print(f"    Product: {result.product_name}, Rating: {result.rating}/5")
            print(f"    Pros: {result.pros}")
            print(f"    Cons: {result.cons}")
            print(f"    Recommend: {result.recommendation}")
        except (AssertionError, TypeError, AttributeError) as e:
            if isinstance(e, (TypeError, AttributeError)):
                print("  ✗ Not implemented yet")
            else:
                print(f"  ✗ Failed: {e}")
    else:
        print("  ℹ Skipped (needs OPENAI_API_KEY)")

    # test exercise 8: SimplePromptTemplate (no API key needed)
    print("\n--- Exercise 8: Prompt Template System ---")
    try:
        tmpl = SimplePromptTemplate(
            "Translate from {source} to {target}: {text}",
            defaults={"source": "English"},
        )
        variables = tmpl.list_variables()
        assert isinstance(variables, list), "list_variables should return a list"
        assert "source" in variables, "Should find 'source' variable"
        assert "target" in variables, "Should find 'target' variable"
        assert "text" in variables, "Should find 'text' variable"

        prompt = tmpl.format(target="French", text="Hello world")
        assert "English" in prompt, "Should use default for 'source'"
        assert "French" in prompt, "Should include provided 'target'"
        assert "Hello world" in prompt, "Should include provided 'text'"

        prompt2 = tmpl.format(source="Spanish", target="English", text="Hola")
        assert "Spanish" in prompt2, "Should override default 'source'"

        print(f"  ✓ SimplePromptTemplate works:")
        print(f"    Variables: {variables}")
        print(f"    Formatted: {prompt}")
    except (AssertionError, TypeError, AttributeError) as e:
        if isinstance(e, (TypeError, AttributeError)):
            print("  ✗ Not implemented yet")
        else:
            print(f"  ✗ Failed: {e}")

    # test exercise 9: function_calling_demo
    print("\n--- Exercise 9: Function Calling ---")
    if has_openai_key:
        try:
            result = function_calling_demo("What's the weather in Tokyo?")
            assert isinstance(result, dict), "Should return a dict"
            assert "tool_called" in result, "Should have 'tool_called' key"
            assert "final_response" in result, "Should have 'final_response' key"
            assert result["tool_called"] == "get_weather", "Should call get_weather"
            print(f"  ✓ function_calling_demo works:")
            print(f"    Tool called: {result['tool_called']}")
            print(f"    Tool args: {result['tool_args']}")
            print(f"    Response: {result['final_response'][:60]}...")
        except (AssertionError, TypeError) as e:
            if isinstance(e, TypeError):
                print("  ✗ Not implemented yet (returns None)")
            else:
                print(f"  ✗ Failed: {e}")
    else:
        print("  ℹ Skipped (needs OPENAI_API_KEY)")

    # test exercise 10: SpecializedChatbot
    print("\n--- Exercise 10: Specialized Chatbot (Mini-Project) ---")
    if has_openai_key:
        try:
            bot = SpecializedChatbot(
                name="PyBot",
                specialty="Python programming",
                provider="openai",
            )
            reply = bot.chat("What is a list comprehension? Answer in one sentence.")
            assert isinstance(reply, str), "chat() should return a string"
            assert len(reply) > 10, "Reply should be substantial"

            stats = bot.get_stats()
            assert isinstance(stats, dict), "get_stats() should return a dict"
            assert stats["message_count"] >= 2, "Should have at least 2 messages"
            assert stats["total_tokens"] > 0, "Should track tokens"
            assert stats["num_requests"] == 1, "Should have 1 request"

            exported = bot.export_conversation()
            assert isinstance(exported, list), "export should return a list"

            bot.reset()
            reset_stats = bot.get_stats()
            assert reset_stats["message_count"] == 0, "reset should clear messages"

            print(f"  ✓ SpecializedChatbot works:")
            print(f"    Reply: {reply[:60]}...")
            print(f"    Stats: {stats['total_tokens']} tokens, ${stats['estimated_cost']:.6f}")
        except (AssertionError, TypeError, AttributeError) as e:
            if isinstance(e, (TypeError, AttributeError)):
                print("  ✗ Not implemented yet")
            else:
                print(f"  ✗ Failed: {e}")
    else:
        print("  ℹ Skipped (needs OPENAI_API_KEY)")

    print("\n" + "=" * 60)
    print("Done! Implement the stubs and re-run to see tests pass.")
    print("Most exercises need API keys — set them in course/.env")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
