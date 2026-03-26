"""
Module 09 Exercises: AI Agents
==============================

8 exercises covering function calling, the tool loop, ReAct agents,
LangChain integration, memory, web search, multi-agent patterns,
and a personal assistant mini-project:
  - Define and register a custom tool (1)
  - Implement the function calling loop with OpenAI (2)
  - Build a simple ReAct agent from scratch (3)
  - Create a LangChain agent with custom tools (4)
  - Add memory to an agent (5)
  - Build a research agent that searches the web (6)
  - Implement the supervisor multi-agent pattern (7)
  - Mini-project: personal assistant agent (8)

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
  - The agent.py module in this folder is a complete reference implementation
  - Start simple, then add features incrementally
"""

import os
import json
from dotenv import load_dotenv

load_dotenv()


# ============================================================================
# Exercise 1: Define and Register a Custom Tool
# ============================================================================

def define_custom_tool():
    """
    Create a custom tool that the LLM can call via function calling.

    Steps:
      1. Define a Python function called `unit_converter` that converts
         between units. It should accept:
           - value (float): the number to convert
           - from_unit (str): source unit (e.g., "miles", "kg", "fahrenheit")
           - to_unit (str): target unit (e.g., "km", "pounds", "celsius")
      2. Support at least these conversions:
           - miles <-> km (1 mile = 1.60934 km)
           - kg <-> pounds (1 kg = 2.20462 pounds)
           - fahrenheit <-> celsius (F = C * 9/5 + 32)
      3. Create the OpenAI tool schema (JSON) describing this function:
           - name: "unit_converter"
           - description: clear explanation of what it does
           - parameters: JSON Schema with value, from_unit, to_unit
      4. Return a dict with keys:
           - "function": the Python function itself
           - "schema": the OpenAI tool schema dict

    Returns:
      dict: {"function": callable, "schema": dict}

    Example:
      >>> result = define_custom_tool()
      >>> result["function"](100, "fahrenheit", "celsius")
      37.77...
      >>> result["schema"]["function"]["name"]
      'unit_converter'
    """
    pass


# ============================================================================
# Exercise 2: Implement the Function Calling Loop with OpenAI
# ============================================================================

def function_calling_loop(user_message, tools_map, tool_schemas, model="gpt-4o-mini"):
    """
    Implement the complete function calling loop with OpenAI's API.

    This is the fundamental pattern behind every AI agent:
      user message → LLM → tool call → execute → result back → LLM → response

    Steps:
      1. Create an OpenAI client
      2. Build the messages list with a system message and the user message
      3. Enter a loop (max 5 iterations):
         a. Call chat.completions.create() with the messages and tool schemas
         b. If the response has no tool_calls → return the text content (done!)
         c. Add the assistant message to the messages list
         d. For each tool call in the response:
            - Parse the function name and arguments
            - Look up the function in tools_map and execute it
            - Add a "tool" role message with the result and tool_call_id
         e. Continue the loop (the LLM will see the tool results)
      4. If the loop exhausts, return the last available content

    Args:
      user_message (str): What the user asked.
      tools_map (dict): {"tool_name": callable} — maps names to functions.
      tool_schemas (list[dict]): OpenAI tool schemas for each tool.
      model (str): OpenAI model to use.

    Returns:
      dict: {
        "response": str (final LLM text response),
        "tool_calls_made": list[dict] (each: {"name": str, "args": dict, "result": str}),
      }

    Example:
      >>> import math
      >>> tools = {"calculator": lambda expression: str(eval(expression))}
      >>> schemas = [{"type": "function", "function": {
      ...     "name": "calculator",
      ...     "description": "Evaluate a math expression",
      ...     "parameters": {"type": "object", "properties": {
      ...         "expression": {"type": "string"}
      ...     }, "required": ["expression"]}
      ... }}]
      >>> result = function_calling_loop("What is 25 * 4?", tools, schemas)
      >>> "100" in result["response"]
      True
    """
    pass


# ============================================================================
# Exercise 3: Build a Simple ReAct Agent from Scratch
# ============================================================================

def react_agent(question, tools_map, tool_descriptions, model="gpt-4o-mini"):
    """
    Build a ReAct (Reason + Act) agent from scratch — no frameworks.

    The ReAct pattern uses a specific prompt format that makes the LLM
    think step by step:
      Thought: I need to figure out X
      Action: tool_name(arg1, arg2)
      Observation: <result of the tool call>
      Thought: Now I know X, I need Y
      Action: another_tool(arg)
      Observation: <result>
      Thought: I have enough info
      Final Answer: <the answer>

    Steps:
      1. Create a system prompt that explains the ReAct format and lists
         available tools with their descriptions
      2. Send the user's question to the LLM
      3. Parse the LLM's response:
         - If it contains "Final Answer:" → extract and return the answer
         - If it contains "Action:" → parse the tool name and arguments
      4. Execute the tool and format the result as "Observation: <result>"
      5. Append everything to the conversation and loop (max 8 iterations)

    Args:
      question (str): The user's question.
      tools_map (dict): {"tool_name": callable} — tool implementations.
      tool_descriptions (str): A string describing available tools for the prompt.
      model (str): OpenAI model to use.

    Returns:
      dict: {
        "answer": str (the final answer),
        "reasoning_trace": list[str] (each step: thoughts, actions, observations),
      }

    Example:
      >>> tools = {"calculator": lambda expr: str(eval(expr))}
      >>> desc = "calculator(expression) - Evaluate a math expression"
      >>> result = react_agent("What is 15% of 200?", tools, desc)
      >>> "30" in result["answer"]
      True
    """
    pass


# ============================================================================
# Exercise 4: Create a LangChain Agent with Custom Tools
# ============================================================================

def langchain_agent_with_tools(question, model_name="gpt-4o-mini"):
    """
    Build an agent using LangChain with custom tools.

    Steps:
      1. Import from langchain:
         - ChatOpenAI (chat model)
         - tool decorator (from langchain_core.tools)
         - create_react_agent and AgentExecutor (from langchain.agents)
         - ChatPromptTemplate (from langchain_core.prompts)
      2. Define at least 2 custom tools using the @tool decorator:
         - A "word_counter" tool that counts words in a string
         - A "reverse_string" tool that reverses a string
      3. Create a ChatOpenAI model instance
      4. Create an agent with create_react_agent() and the tools
      5. Wrap it in AgentExecutor
      6. Invoke with the question

    Args:
      question (str): The user's question.
      model_name (str): LangChain-compatible model name.

    Returns:
      dict: {
        "output": str (the agent's answer),
        "tools_used": list[str] (names of tools the agent called),
      }

    Example:
      >>> result = langchain_agent_with_tools("How many words are in 'hello world foo bar'?")
      >>> "4" in result["output"]
      True
    """
    pass


# ============================================================================
# Exercise 5: Add Memory to an Agent
# ============================================================================

def agent_with_memory():
    """
    Build an agent that remembers previous conversations.

    Steps:
      1. Create an OpenAI client
      2. Maintain a messages list that persists across calls
      3. Create a class or closure that exposes a `chat(message)` method
      4. Each call to `chat()` should:
         a. Append the user message to history
         b. Call the LLM with the full history
         c. Append the assistant response to history
         d. Return the response text
      5. The agent should remember context from earlier messages

    Returns:
      A callable (function or object with `chat` method) that:
        - Accepts a string message
        - Returns a string response
        - Remembers conversation history between calls

    Example:
      >>> agent = agent_with_memory()
      >>> agent.chat("My name is Alice")
      "Nice to meet you, Alice!..."
      >>> agent.chat("What's my name?")
      "Your name is Alice..."  # It remembers!
    """
    pass


# ============================================================================
# Exercise 6: Build a Research Agent That Searches the Web
# ============================================================================

def research_agent(topic, model="gpt-4o-mini"):
    """
    Build an agent that researches a topic by searching the web.

    Steps:
      1. Create a web_search tool using httpx to query DuckDuckGo:
         - URL: https://html.duckduckgo.com/html/
         - Parse results from the HTML response
         - Return top 5 result snippets
      2. Create a "summarize" tool that takes text and returns a summary
         (use the LLM itself to summarize)
      3. Set up function calling with OpenAI
      4. Give the agent a system prompt:
         "You are a research assistant. Search the web to find information
          about the given topic. Perform multiple searches if needed.
          Synthesize your findings into a comprehensive summary."
      5. Run the tool loop until the agent produces a final answer

    Args:
      topic (str): What to research.
      model (str): OpenAI model to use.

    Returns:
      dict: {
        "summary": str (the research summary),
        "searches_made": list[str] (the search queries used),
        "sources_found": int (number of unique sources),
      }

    Example:
      >>> result = research_agent("Latest developments in AI agents 2025")
      >>> len(result["summary"]) > 100
      True
      >>> len(result["searches_made"]) >= 1
      True
    """
    pass


# ============================================================================
# Exercise 7: Implement the Supervisor Multi-Agent Pattern
# ============================================================================

def supervisor_agent(task, model="gpt-4o-mini"):
    """
    Implement the supervisor (boss/worker) multi-agent pattern.

    Architecture:
      - Supervisor agent: decides which specialist to delegate to
      - Writer agent: drafts text content
      - Coder agent: writes and explains code
      - Analyst agent: analyzes data and provides insights

    Steps:
      1. Define each specialist as a function that calls the LLM with a
         specific system prompt:
         - writer_agent(task) → system prompt focuses on clear, engaging writing
         - coder_agent(task) → system prompt focuses on clean, documented code
         - analyst_agent(task) → system prompt focuses on data analysis
      2. Define the supervisor's tools:
         - delegate_to_writer(task: str)
         - delegate_to_coder(task: str)
         - delegate_to_analyst(task: str)
      3. The supervisor gets a system prompt explaining its role:
         "You are a supervisor. Analyze the user's request and delegate to
          the right specialist. You can delegate to multiple specialists
          and combine their outputs."
      4. Run the supervisor with function calling — it picks the right
         specialist(s) and synthesizes the results.

    Args:
      task (str): The task to accomplish.
      model (str): OpenAI model to use.

    Returns:
      dict: {
        "result": str (the final combined output),
        "delegations": list[dict] (each: {"specialist": str, "task": str, "output": str}),
      }

    Example:
      >>> result = supervisor_agent("Write a Python function to sort a list and explain how it works")
      >>> len(result["delegations"]) >= 1
      True
    """
    pass


# ============================================================================
# Exercise 8: Mini-Project — Personal Assistant Agent
# ============================================================================

def personal_assistant():
    """
    Build a personal assistant agent that combines multiple capabilities.

    Your agent should support these tools:
      1. calculator — evaluate math expressions
      2. web_search — search the web for information (use httpx + DuckDuckGo)
      3. read_file — read local files
      4. python_exec — execute Python code and return output
      5. note_taker — save and retrieve notes (use a dict as storage)

    Requirements:
      - Maintain conversation history (memory)
      - Handle multi-step tasks (e.g., "search for X, then calculate Y based on the result")
      - Graceful error handling (tool failures shouldn't crash the agent)
      - Return structured results with the reasoning trace

    Returns:
      An Agent-like object with:
        - run(message: str) -> str: process a message and return a response
        - get_history() -> list: return conversation history
        - reset() -> None: clear the conversation

    The agent should handle queries like:
      - "What's 15% of 847?" (calculator)
      - "Search for the current population of Tokyo" (web_search)
      - "Read the file README.md and summarize it" (read_file)
      - "Write a Python function that generates Fibonacci numbers" (python_exec)
      - "Remember that my meeting is at 3pm" / "What time is my meeting?" (note_taker)

    Example:
      >>> assistant = personal_assistant()
      >>> response = assistant.run("What is the square root of 256?")
      >>> "16" in response
      True
      >>> assistant.run("Remember: dentist appointment Tuesday 2pm")
      '...'
      >>> "dentist" in assistant.run("What appointments do I have?").lower()
      True

    Hint: You can use the Agent class from agent.py as a starting point,
    or build from scratch using the patterns from notebooks 01-03.
    """
    pass


# ============================================================================
# Test Runner
# ============================================================================

def run_tests():
    """Run basic validation on each exercise."""
    results = []

    # Exercise 1: Define and Register a Custom Tool
    print("=" * 60)
    print("Exercise 1: Define and Register a Custom Tool")
    print("=" * 60)
    try:
        result = define_custom_tool()
        assert result is not None, "Function returned None — implement it!"
        assert "function" in result, "Result must have 'function' key"
        assert "schema" in result, "Result must have 'schema' key"
        assert callable(result["function"]), "'function' must be callable"
        assert result["schema"]["function"]["name"] == "unit_converter", "Tool name should be 'unit_converter'"
        converted = result["function"](100, "fahrenheit", "celsius")
        assert abs(converted - 37.778) < 0.1, f"100°F should be ~37.78°C, got {converted}"
        converted_km = result["function"](1, "miles", "km")
        assert abs(converted_km - 1.60934) < 0.01, f"1 mile should be ~1.609 km, got {converted_km}"
        print("PASSED: Tool defined correctly with valid schema and conversions\n")
        results.append(("Exercise 1", "PASSED"))
    except AssertionError as e:
        print(f"NEEDS WORK: {e}\n")
        results.append(("Exercise 1", f"NEEDS WORK: {e}"))
    except Exception as e:
        print(f"ERROR: {e}\n")
        results.append(("Exercise 1", f"ERROR: {e}"))

    # Exercise 2: Function Calling Loop
    print("=" * 60)
    print("Exercise 2: Function Calling Loop with OpenAI")
    print("=" * 60)
    try:
        if not os.getenv("OPENAI_API_KEY"):
            print("SKIPPED: OPENAI_API_KEY not set\n")
            results.append(("Exercise 2", "SKIPPED"))
        else:
            tools_map = {"calculator": lambda expression: str(eval(expression))}
            schemas = [{"type": "function", "function": {
                "name": "calculator",
                "description": "Evaluate a mathematical expression",
                "parameters": {"type": "object", "properties": {
                    "expression": {"type": "string", "description": "Math expression"}
                }, "required": ["expression"]}
            }}]
            result = function_calling_loop("What is 42 * 58?", tools_map, schemas)
            assert result is not None, "Function returned None — implement it!"
            assert "response" in result, "Result must have 'response' key"
            assert "2436" in result["response"], f"42*58=2436 not found in response: {result['response'][:100]}"
            print(f"PASSED: Got correct answer with {len(result.get('tool_calls_made', []))} tool call(s)\n")
            results.append(("Exercise 2", "PASSED"))
    except AssertionError as e:
        print(f"NEEDS WORK: {e}\n")
        results.append(("Exercise 2", f"NEEDS WORK: {e}"))
    except Exception as e:
        print(f"ERROR: {e}\n")
        results.append(("Exercise 2", f"ERROR: {e}"))

    # Exercise 3: ReAct Agent
    print("=" * 60)
    print("Exercise 3: ReAct Agent from Scratch")
    print("=" * 60)
    try:
        if not os.getenv("OPENAI_API_KEY"):
            print("SKIPPED: OPENAI_API_KEY not set\n")
            results.append(("Exercise 3", "SKIPPED"))
        else:
            tools = {"calculator": lambda expr: str(eval(expr))}
            desc = "calculator(expression) - Evaluate a mathematical expression. Example: calculator(2 + 3)"
            result = react_agent("What is 15% of 200?", tools, desc)
            assert result is not None, "Function returned None — implement it!"
            assert "answer" in result, "Result must have 'answer' key"
            assert "30" in result["answer"], f"15% of 200 = 30, not found in: {result['answer'][:100]}"
            print(f"PASSED: Agent found the answer in {len(result.get('reasoning_trace', []))} steps\n")
            results.append(("Exercise 3", "PASSED"))
    except AssertionError as e:
        print(f"NEEDS WORK: {e}\n")
        results.append(("Exercise 3", f"NEEDS WORK: {e}"))
    except Exception as e:
        print(f"ERROR: {e}\n")
        results.append(("Exercise 3", f"ERROR: {e}"))

    # Exercise 4: LangChain Agent
    print("=" * 60)
    print("Exercise 4: LangChain Agent with Custom Tools")
    print("=" * 60)
    try:
        if not os.getenv("OPENAI_API_KEY"):
            print("SKIPPED: OPENAI_API_KEY not set\n")
            results.append(("Exercise 4", "SKIPPED"))
        else:
            result = langchain_agent_with_tools("How many words are in the sentence 'The quick brown fox jumps'?")
            assert result is not None, "Function returned None — implement it!"
            assert "output" in result, "Result must have 'output' key"
            assert "5" in result["output"], f"Expected 5 words, got: {result['output'][:100]}"
            print(f"PASSED: Agent used tools: {result.get('tools_used', [])}\n")
            results.append(("Exercise 4", "PASSED"))
    except AssertionError as e:
        print(f"NEEDS WORK: {e}\n")
        results.append(("Exercise 4", f"NEEDS WORK: {e}"))
    except ImportError as e:
        print(f"SKIPPED: LangChain not installed — {e}\n")
        results.append(("Exercise 4", "SKIPPED (LangChain not installed)"))
    except Exception as e:
        print(f"ERROR: {e}\n")
        results.append(("Exercise 4", f"ERROR: {e}"))

    # Exercise 5: Agent with Memory
    print("=" * 60)
    print("Exercise 5: Agent with Memory")
    print("=" * 60)
    try:
        if not os.getenv("OPENAI_API_KEY"):
            print("SKIPPED: OPENAI_API_KEY not set\n")
            results.append(("Exercise 5", "SKIPPED"))
        else:
            agent = agent_with_memory()
            assert agent is not None, "Function returned None — implement it!"
            assert hasattr(agent, "chat"), "Agent must have a 'chat' method"
            resp1 = agent.chat("My favorite color is blue. Remember that.")
            assert resp1 is not None, "chat() returned None"
            resp2 = agent.chat("What is my favorite color?")
            assert "blue" in resp2.lower(), f"Agent didn't remember 'blue': {resp2[:100]}"
            print(f"PASSED: Agent remembers context across turns\n")
            results.append(("Exercise 5", "PASSED"))
    except AssertionError as e:
        print(f"NEEDS WORK: {e}\n")
        results.append(("Exercise 5", f"NEEDS WORK: {e}"))
    except Exception as e:
        print(f"ERROR: {e}\n")
        results.append(("Exercise 5", f"ERROR: {e}"))

    # Exercise 6: Research Agent
    print("=" * 60)
    print("Exercise 6: Research Agent")
    print("=" * 60)
    try:
        if not os.getenv("OPENAI_API_KEY"):
            print("SKIPPED: OPENAI_API_KEY not set\n")
            results.append(("Exercise 6", "SKIPPED"))
        else:
            result = research_agent("Python programming language history")
            assert result is not None, "Function returned None — implement it!"
            assert "summary" in result, "Result must have 'summary' key"
            assert len(result["summary"]) > 50, f"Summary too short: {len(result['summary'])} chars"
            assert "searches_made" in result, "Result must have 'searches_made' key"
            print(f"PASSED: Researched with {len(result['searches_made'])} search(es), {result.get('sources_found', 0)} sources\n")
            results.append(("Exercise 6", "PASSED"))
    except AssertionError as e:
        print(f"NEEDS WORK: {e}\n")
        results.append(("Exercise 6", f"NEEDS WORK: {e}"))
    except Exception as e:
        print(f"ERROR: {e}\n")
        results.append(("Exercise 6", f"ERROR: {e}"))

    # Exercise 7: Supervisor Multi-Agent
    print("=" * 60)
    print("Exercise 7: Supervisor Multi-Agent Pattern")
    print("=" * 60)
    try:
        if not os.getenv("OPENAI_API_KEY"):
            print("SKIPPED: OPENAI_API_KEY not set\n")
            results.append(("Exercise 7", "SKIPPED"))
        else:
            result = supervisor_agent("Explain the concept of recursion and write a Python example")
            assert result is not None, "Function returned None — implement it!"
            assert "result" in result, "Result must have 'result' key"
            assert "delegations" in result, "Result must have 'delegations' key"
            assert len(result["delegations"]) >= 1, "Should delegate to at least 1 specialist"
            print(f"PASSED: Supervisor delegated to {len(result['delegations'])} specialist(s)\n")
            results.append(("Exercise 7", "PASSED"))
    except AssertionError as e:
        print(f"NEEDS WORK: {e}\n")
        results.append(("Exercise 7", f"NEEDS WORK: {e}"))
    except Exception as e:
        print(f"ERROR: {e}\n")
        results.append(("Exercise 7", f"ERROR: {e}"))

    # Exercise 8: Personal Assistant
    print("=" * 60)
    print("Exercise 8: Personal Assistant Agent (Mini-Project)")
    print("=" * 60)
    try:
        if not os.getenv("OPENAI_API_KEY"):
            print("SKIPPED: OPENAI_API_KEY not set\n")
            results.append(("Exercise 8", "SKIPPED"))
        else:
            assistant = personal_assistant()
            assert assistant is not None, "Function returned None — implement it!"
            assert hasattr(assistant, "run"), "Assistant must have a 'run' method"
            assert hasattr(assistant, "get_history"), "Assistant must have a 'get_history' method"
            assert hasattr(assistant, "reset"), "Assistant must have a 'reset' method"
            resp = assistant.run("What is the square root of 256?")
            assert "16" in resp, f"Expected 16 in response: {resp[:100]}"
            history = assistant.get_history()
            assert len(history) > 0, "History should not be empty after a query"
            print(f"PASSED: Assistant answered correctly with {len(history)} messages in history\n")
            results.append(("Exercise 8", "PASSED"))
    except AssertionError as e:
        print(f"NEEDS WORK: {e}\n")
        results.append(("Exercise 8", f"NEEDS WORK: {e}"))
    except Exception as e:
        print(f"ERROR: {e}\n")
        results.append(("Exercise 8", f"ERROR: {e}"))

    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for name, status in results:
        icon = "✓" if status == "PASSED" else "○" if "SKIP" in status else "✗"
        print(f"  {icon} {name}: {status}")
    passed = sum(1 for _, s in results if s == "PASSED")
    print(f"\n  {passed}/{len(results)} exercises passed")


if __name__ == "__main__":
    run_tests()
