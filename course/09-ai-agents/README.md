# Module 09: AI Agents

Build AI systems that don't just talk — they *act*. An agent is an LLM that can use tools. Instead of just generating text, it can search the web, run code, call APIs, read files. Think of it as giving the LLM hands.

**Duration**: 4-5 days
**Prerequisites**: [Module 08 — RAG Applications](../08-rag-applications/)

## What You'll Learn

1. Understand function/tool calling — the foundation of agents (LLM decides which function to call, you execute it)
2. Build agents with LangChain and LangGraph — production-grade agent frameworks
3. Implement the ReAct pattern — Reason → Act → Observe → Repeat until done
4. Design multi-agent systems — supervisor, pipeline, and debate patterns
5. Add memory, streaming, and error handling to agents
6. Evaluate agent performance — testing strategies for non-deterministic systems

## Why Agents Matter

> An LLM without tools is like a developer without a computer — they can think, but they can't do anything.

ChatGPT can explain how to search the web, but it can't *actually* search the web (unless you give it a tool). Function calling is the bridge: the LLM outputs a structured request ("call `web_search` with query `latest AI news`"), you execute it, and send the result back. The LLM then reasons about the result and decides what to do next.

**JS analogy**: Think of it like middleware in Express. Each tool is a route handler. The LLM is the router — it inspects the "request" (user's question), decides which "handler" (tool) to dispatch to, and composes the final "response" from the results. Agents are just a while loop around this pattern.

```
User: "What's the weather in NYC and should I bring an umbrella?"
        │
        ▼
┌─────────────────┐
│   LLM Reasons    │  → "I need to check the weather first"
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Tool: Weather   │  → get_weather("New York City")
│   API Call       │  → { "temp": 58, "condition": "rain", "chance": 85% }
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   LLM Reasons    │  → "It's rainy. I can answer now."
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Final Answer    │  → "It's 58°F and rainy in NYC. Definitely bring an umbrella!"
└─────────────────┘
```

## Notebooks

| # | Notebook | What You'll Build |
|---|----------|-------------------|
| 1 | [Function Calling](./01_function_calling.ipynb) | Tool calling loop from scratch with OpenAI and Claude |
| 2 | [LangChain Basics](./02_langchain_basics.ipynb) | Chains, tools, and memory with LangChain |
| 3 | [Build an Agent](./03_build_an_agent.ipynb) | ReAct agent from scratch and with LangGraph |
| 4 | [Multi-Agent Systems](./04_multi_agent.ipynb) | Supervisor, pipeline, and debate patterns |

## Reusable Module

The [agent.py](./agent.py) module provides a production-ready `Agent` class with configurable tools, memory, streaming, and tracing. You'll reuse this in Module 10's full-stack app.

```python
from agent import Agent, calculator, web_search, python_eval

agent = Agent(
    tools=[calculator, web_search, python_eval],
    system_prompt="You are a helpful assistant.",
)
response = agent.run("What is 2^10 and is that more than 1000?")
print(response)
```

## Exercises

After finishing the notebooks, solidify your understanding with [exercises.py](./exercises.py) — 8 exercises covering tool definitions, the function calling loop, ReAct agents, LangChain agents, memory, web search, multi-agent patterns, and a personal assistant mini-project.

```bash
cd course/09-ai-agents
python exercises.py
```

## Mini-Project: Web-Searching AI Agent

By the end of this module you'll build a complete AI agent that can:

- Search the web for real-time information
- Execute Python code for calculations and data analysis
- Read and analyze files
- Maintain conversation history across turns
- Explain its reasoning step by step
- Handle errors gracefully and retry

Detailed instructions are in the exercises (Exercise 8).

## External Resources

- [OpenAI Function Calling Guide](https://platform.openai.com/docs/guides/function-calling) — the official reference for tool use
- [Anthropic Tool Use Docs](https://docs.anthropic.com/en/docs/build-with-claude/tool-use) — Claude's approach to tool calling
- [LangChain Agents Documentation](https://python.langchain.com/docs/concepts/agents/) — framework-level agent abstractions
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/) — agents as state machines
- [ReAct Paper](https://arxiv.org/abs/2210.03629) — the foundational paper on reasoning + acting
- [Lilian Weng's Agent Blog](https://lilianweng.github.io/posts/2023-06-23-agent/) — excellent deep-dive on agent architectures

## Key Takeaways

- **Function calling is the foundation** — the LLM doesn't execute tools; it tells you what to call and you execute it. The loop is: user → LLM → tool call → you execute → result back to LLM → repeat.
- **ReAct = Reason + Act** — the agent thinks about what to do, does it, observes the result, and repeats. This loop is the core of every agent.
- **Frameworks help, but understand the primitives** — LangChain and LangGraph save boilerplate, but you should be able to build the tool loop from scratch.
- **Memory makes agents useful** — without memory, every turn starts from scratch. With memory, agents can handle multi-step tasks across turns.
- **Multi-agent is powerful but complex** — start with a single agent. Only add multiple agents when tasks are genuinely different and benefit from specialization.
- **Agents are non-deterministic** — the same input can produce different tool call sequences. Testing requires different strategies than traditional software.

## Next Step

Now that you can build agents that take actions in the world, move on to [Module 10: Production AI Apps](../10-production-ai-apps/) to package everything into a full-stack, deployable AI application with FastAPI, proper error handling, and production infrastructure.
