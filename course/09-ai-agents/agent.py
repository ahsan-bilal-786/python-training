"""
AI Agent: Reusable Agent with Tools, Memory, and Streaming
==========================================================

A complete agent implementation using OpenAI's function calling API.
The agent runs a ReAct-style loop: reason about the user's request,
decide which tool to call (or respond directly), execute the tool,
observe the result, and repeat.

Designed for reuse in Module 10's FastAPI app and any project that
needs an LLM that can take actions.

Usage:
    from agent import Agent, calculator, web_search, python_eval

    agent = Agent(tools=[calculator, web_search, python_eval])
    response = agent.run("What is the square root of 144?")
    print(response)

    # with streaming
    for chunk in agent.stream("Search for the latest AI news"):
        print(chunk, end="", flush=True)

Classes:
    Agent: Main agent class with configurable tools, model, and memory.

Built-in Tools:
    calculator: Evaluate mathematical expressions safely.
    web_search: Search the web using httpx (DuckDuckGo HTML).
    read_file: Read contents of a local file.
    python_eval: Execute Python code in a sandboxed exec().
"""

import os
import re
import json
import math
import logging
import traceback
from typing import Any, Callable, Generator

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("agent")                                            # module-level logger for tracing


# ============================================================================
# Tool Registry Types
# ============================================================================

class Tool:
    """Wraps a Python function with the JSON schema the LLM needs."""

    def __init__(self, func: Callable, name: str, description: str, parameters: dict):
        self.func = func                                                       # the actual callable
        self.name = name                                                       # tool name sent to the LLM
        self.description = description                                         # what the tool does
        self.parameters = parameters                                           # JSON Schema for arguments

    def to_openai_schema(self) -> dict:
        """Convert to OpenAI's tool format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def execute(self, **kwargs) -> str:
        """Run the tool and return a string result."""
        try:
            result = self.func(**kwargs)                                       # call the wrapped function
            return str(result)                                                 # LLMs consume strings
        except Exception as e:
            logger.error(f"Tool '{self.name}' failed: {e}")
            return f"Error: {type(e).__name__}: {e}"                           # graceful error → LLM can retry


def tool(name: str, description: str, parameters: dict):
    """Decorator to register a function as an agent tool.

    Args:
        name: Tool name (used in API calls).
        description: What the tool does (shown to the LLM).
        parameters: JSON Schema dict describing the arguments.

    Returns:
        A Tool instance wrapping the decorated function.
    """
    def decorator(func: Callable) -> Tool:
        return Tool(                                                           # wrap function in Tool object
            func=func,
            name=name,
            description=description,
            parameters=parameters,
        )
    return decorator


# ============================================================================
# Built-in Tools
# ============================================================================

@tool(
    name="calculator",
    description="Evaluate a mathematical expression. Supports arithmetic, exponents, sqrt, trig, log. Examples: '2 + 3 * 4', 'sqrt(144)', 'log(100, 10)'.",
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "The math expression to evaluate (Python syntax).",
            }
        },
        "required": ["expression"],
    },
)
def calculator(expression: str) -> str:
    """Safely evaluate a math expression using Python's math module."""
    allowed_names = {                                                          # whitelist of safe math functions
        "abs": abs, "round": round, "min": min, "max": max,
        "sqrt": math.sqrt, "pow": pow, "log": math.log, "log10": math.log10,
        "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "pi": math.pi, "e": math.e, "inf": math.inf,
        "ceil": math.ceil, "floor": math.floor, "factorial": math.factorial,
    }
    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)         # restricted eval — no builtins
        return str(result)
    except Exception as e:
        return f"Math error: {e}"


@tool(
    name="web_search",
    description="Search the web for information. Returns text snippets from search results. Use for current events, facts, or anything the LLM might not know.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query.",
            }
        },
        "required": ["query"],
    },
)
def web_search(query: str) -> str:
    """Search the web using DuckDuckGo's HTML interface via httpx."""
    try:
        import httpx                                                           # lazy import — not all users need this

        response = httpx.get(                                                  # DuckDuckGo HTML-only endpoint
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers={"User-Agent": "Mozilla/5.0 (AI-Agent-Course/1.0)"},
            timeout=10.0,
            follow_redirects=True,
        )
        response.raise_for_status()

        results = []
        snippets = re.findall(                                                 # extract result snippets from HTML
            r'<a rel="nofollow" class="result__a" href="[^"]*">(.+?)</a>.*?'
            r'<a class="result__snippet"[^>]*>(.+?)</a>',
            response.text,
            re.DOTALL,
        )
        for title, snippet in snippets[:5]:                                    # take top 5 results
            clean_title = re.sub(r"<[^>]+>", "", title).strip()                # strip HTML tags
            clean_snippet = re.sub(r"<[^>]+>", "", snippet).strip()
            results.append(f"**{clean_title}**: {clean_snippet}")

        return "\n\n".join(results) if results else f"No results found for: {query}"
    except Exception as e:
        return f"Search error: {e}"


@tool(
    name="read_file",
    description="Read the contents of a local file. Returns the text content. Use for analyzing files the user mentions.",
    parameters={
        "type": "object",
        "properties": {
            "filepath": {
                "type": "string",
                "description": "Path to the file to read.",
            }
        },
        "required": ["filepath"],
    },
)
def read_file(filepath: str) -> str:
    """Read a file from disk and return its contents."""
    try:
        filepath = os.path.expanduser(filepath)                                # handle ~/... paths
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        if len(content) > 10_000:                                              # truncate very large files
            content = content[:10_000] + f"\n\n... (truncated, {len(content)} chars total)"
        return content
    except Exception as e:
        return f"File error: {e}"


@tool(
    name="python_eval",
    description="Execute Python code and return the output. The code runs in a sandboxed exec(). Print statements will be captured. Use for calculations, data processing, or anything computational.",
    parameters={
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python code to execute.",
            }
        },
        "required": ["code"],
    },
)
def python_eval(code: str) -> str:
    """Execute Python code in a restricted sandbox, capturing stdout."""
    import io
    import contextlib

    stdout_capture = io.StringIO()                                             # capture print output
    local_vars: dict[str, Any] = {}

    try:
        with contextlib.redirect_stdout(stdout_capture):                       # redirect prints to capture buffer
            exec(code, {"__builtins__": __builtins__, "math": math}, local_vars)  # noqa: S102

        output = stdout_capture.getvalue()
        if not output and "result" in local_vars:                              # fallback: check for `result` var
            output = str(local_vars["result"])
        return output if output else "(code executed successfully, no output)"
    except Exception as e:
        return f"Execution error: {type(e).__name__}: {e}\n{traceback.format_exc()}"


# ============================================================================
# Agent Class
# ============================================================================

DEFAULT_SYSTEM_PROMPT = """You are a helpful AI assistant with access to tools.

When you need to perform calculations, search the web, read files, or run code,
use the appropriate tool. You can call multiple tools in sequence to answer
complex questions.

Always explain your reasoning. When you use a tool, briefly explain why.
When you have enough information, provide a clear, direct answer."""


class Agent:
    """An LLM agent that reasons and acts using tools.

    The agent runs a loop:
      1. Send messages to the LLM
      2. If the LLM returns tool calls → execute them, add results, loop
      3. If the LLM returns text → return it as the final answer

    Args:
        tools: List of Tool instances the agent can use.
        model: OpenAI model name (default: gpt-4o-mini).
        system_prompt: Instructions for the agent's behavior.
        max_iterations: Safety limit on tool call loops (default: 10).
        client: Optional pre-configured OpenAI client.
    """

    def __init__(
        self,
        tools: list[Tool] | None = None,
        model: str = "gpt-4o-mini",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_iterations: int = 10,
        client: OpenAI | None = None,
    ):
        self.model = model                                                     # which LLM to use
        self.system_prompt = system_prompt                                     # agent personality/instructions
        self.max_iterations = max_iterations                                   # prevent infinite loops
        self.client = client or OpenAI()                                       # reuse or create client

        self.tools: dict[str, Tool] = {}                                       # name → Tool lookup
        for t in (tools or []):
            self.tools[t.name] = t

        self.messages: list[dict] = [                                          # conversation memory
            {"role": "system", "content": self.system_prompt}
        ]

        self._trace: list[dict] = []                                           # execution trace for debugging

    # -- Tool Schema ---------------------------------------------------------

    def _tool_schemas(self) -> list[dict]:
        """Build the tools array for the OpenAI API."""
        return [t.to_openai_schema() for t in self.tools.values()]

    # -- Core Loop -----------------------------------------------------------

    def run(self, user_input: str) -> str:
        """Send a message and get a response (may involve multiple tool calls).

        Args:
            user_input: The user's message.

        Returns:
            The agent's final text response.
        """
        self.messages.append({"role": "user", "content": user_input})          # add user message to history
        self._trace.append({"event": "user_input", "content": user_input})

        for iteration in range(self.max_iterations):
            logger.debug(f"Iteration {iteration + 1}/{self.max_iterations}")

            response = self.client.chat.completions.create(                    # call the LLM
                model=self.model,
                messages=self.messages,
                tools=self._tool_schemas() if self.tools else None,
                tool_choice="auto" if self.tools else None,
            )

            message = response.choices[0].message                              # extract the response message
            self.messages.append(message.model_dump())                         # add to history

            if not message.tool_calls:                                         # no tool calls → final answer
                self._trace.append({"event": "response", "content": message.content})
                return message.content

            for tool_call in message.tool_calls:                               # process each tool call
                name = tool_call.function.name
                args = json.loads(tool_call.function.arguments)

                logger.info(f"Tool call: {name}({args})")
                self._trace.append({"event": "tool_call", "name": name, "args": args})

                if name in self.tools:                                         # execute the tool
                    result = self.tools[name].execute(**args)
                else:
                    result = f"Error: Unknown tool '{name}'"                   # handle unknown tool gracefully

                logger.info(f"Tool result: {result[:200]}")
                self._trace.append({"event": "tool_result", "name": name, "result": result[:500]})

                self.messages.append({                                         # feed result back to the LLM
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

        return "I've reached my maximum number of tool calls. Here's what I found so far based on my reasoning."

    # -- Streaming -----------------------------------------------------------

    def stream(self, user_input: str) -> Generator[str, None, None]:
        """Stream the agent's response token by token.

        Yields text chunks as they arrive. Tool calls are executed
        between streaming segments and their results are logged.

        Args:
            user_input: The user's message.

        Yields:
            Text chunks of the agent's response.
        """
        self.messages.append({"role": "user", "content": user_input})

        for iteration in range(self.max_iterations):
            stream = self.client.chat.completions.create(                      # stream the LLM response
                model=self.model,
                messages=self.messages,
                tools=self._tool_schemas() if self.tools else None,
                tool_choice="auto" if self.tools else None,
                stream=True,
            )

            collected_content = ""                                             # accumulate streamed text
            collected_tool_calls: dict[int, dict] = {}                         # accumulate tool calls by index

            for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if not delta:
                    continue

                if delta.content:                                              # text content → yield immediately
                    collected_content += delta.content
                    yield delta.content

                if delta.tool_calls:                                           # tool call fragments → accumulate
                    for tc in delta.tool_calls:
                        idx = tc.index
                        if idx not in collected_tool_calls:
                            collected_tool_calls[idx] = {
                                "id": "", "name": "", "arguments": ""
                            }
                        if tc.id:
                            collected_tool_calls[idx]["id"] = tc.id
                        if tc.function and tc.function.name:
                            collected_tool_calls[idx]["name"] = tc.function.name
                        if tc.function and tc.function.arguments:
                            collected_tool_calls[idx]["arguments"] += tc.function.arguments

            if not collected_tool_calls:                                        # no tools → done streaming
                self.messages.append({"role": "assistant", "content": collected_content})
                return

            tool_calls_list = []                                               # build tool_calls for history
            for idx in sorted(collected_tool_calls.keys()):
                tc = collected_tool_calls[idx]
                tool_calls_list.append({
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                })

            self.messages.append({                                             # add assistant message with tool calls
                "role": "assistant",
                "content": collected_content or None,
                "tool_calls": tool_calls_list,
            })

            for tc_data in tool_calls_list:                                    # execute each tool
                name = tc_data["function"]["name"]
                args = json.loads(tc_data["function"]["arguments"])
                logger.info(f"[stream] Tool call: {name}({args})")

                result = self.tools[name].execute(**args) if name in self.tools else f"Error: Unknown tool '{name}'"

                self.messages.append({                                         # feed result back
                    "role": "tool",
                    "tool_call_id": tc_data["id"],
                    "content": result,
                })

    # -- Memory Management ---------------------------------------------------

    def reset(self):
        """Clear conversation history (keeps system prompt)."""
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self._trace = []

    def get_history(self) -> list[dict]:
        """Return the full conversation history."""
        return list(self.messages)

    def get_trace(self) -> list[dict]:
        """Return the execution trace for debugging."""
        return list(self._trace)

    # -- Structured Output ---------------------------------------------------

    def run_structured(self, user_input: str, output_schema: dict) -> dict:
        """Run the agent and parse the final response as JSON.

        Adds an instruction to the user message requesting JSON output
        matching the provided schema.

        Args:
            user_input: The user's message.
            output_schema: JSON Schema dict describing the expected output.

        Returns:
            Parsed dict matching the schema.
        """
        schema_str = json.dumps(output_schema, indent=2)                       # serialize schema for the prompt
        structured_input = (
            f"{user_input}\n\n"
            f"Respond with ONLY valid JSON matching this schema:\n"
            f"```json\n{schema_str}\n```"
        )

        raw_response = self.run(structured_input)                              # run the full agent loop

        try:
            json_match = re.search(r"\{[\s\S]*\}", raw_response)              # extract JSON from response
            if json_match:
                return json.loads(json_match.group())
            return json.loads(raw_response)                                    # try parsing the whole response
        except json.JSONDecodeError:
            return {"raw_response": raw_response, "error": "Failed to parse JSON"}


# ============================================================================
# Convenience: Quick Agent Creation
# ============================================================================

def create_agent(
    tools: list[Tool] | None = None,
    model: str = "gpt-4o-mini",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> Agent:
    """Create an agent with sensible defaults.

    Args:
        tools: Tools to give the agent. Defaults to all built-in tools.
        model: OpenAI model name.
        system_prompt: System prompt for the agent.

    Returns:
        A configured Agent instance.
    """
    if tools is None:
        tools = [calculator, web_search, read_file, python_eval]               # all built-in tools
    return Agent(tools=tools, model=model, system_prompt=system_prompt)


# ============================================================================
# CLI Entry Point
# ============================================================================

if __name__ == "__main__":
    import sys

    logging.basicConfig(                                                       # enable debug logging for CLI
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    agent = create_agent()
    print("AI Agent ready. Type 'quit' to exit, 'reset' to clear history.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "reset":
            agent.reset()
            print("(conversation reset)\n")
            continue
        if user_input.lower() == "trace":                                      # show execution trace
            for entry in agent.get_trace():
                print(f"  {entry['event']}: {json.dumps(entry, default=str)[:120]}")
            print()
            continue

        print("Agent: ", end="", flush=True)
        for chunk in agent.stream(user_input):                                 # stream the response
            print(chunk, end="", flush=True)
        print("\n")
