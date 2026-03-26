# Module 06: LLM APIs & Prompt Engineering

This is the most important module for your day-to-day work as an AI engineer. Everything you learned in Modules 01–05 was building up to this: calling real LLM APIs, writing effective prompts, and getting structured, reliable output from models. These are the skills you'll use every single day.

**Duration**: 4-5 days
**Prerequisites**: [Module 05 — Understanding LLMs](../05-understanding-llms/)

## What You'll Learn

1. Use the OpenAI API — chat completions, streaming, parameters, error handling, cost tracking
2. Use the Anthropic API — Claude's message format, streaming, and strengths
3. Master prompt engineering techniques — zero-shot, few-shot, chain-of-thought, role prompting, and more
4. Get structured output from LLMs — JSON mode, Pydantic validation, function calling, tool use
5. Build reusable prompt templates and a common interface across providers
6. Understand cost, latency, and reliability trade-offs in production

## Why This Matters

> Knowing how to call an API is table stakes. The difference between a junior and senior AI engineer is prompt engineering — getting the model to do exactly what you need, reliably, in the format you need, at a cost you can afford.

Every module after this one (RAG, agents, production apps) builds directly on these skills. If you master this module, everything else clicks into place.

```
Your App → Prompt Engineering → LLM API → Structured Output → Your App
  ↑            ↑                   ↑              ↑
  Module 10    Module 06           Module 06      Module 06
```

## Notebooks

| # | Notebook | What You'll Learn |
|---|----------|-------------------|
| 1 | [OpenAI API](./01_openai_api.ipynb) | Chat completions, streaming, parameters, error handling, cost tracking |
| 2 | [Anthropic API](./02_anthropic_api.ipynb) | Claude's API, strengths, and a common interface across providers |
| 3 | [Prompt Engineering](./03_prompt_engineering.ipynb) | Zero-shot, few-shot, CoT, role prompting, templates, advanced techniques |
| 4 | [Structured Output](./04_structured_output.ipynb) | JSON mode, Pydantic, function calling, tool use, data extraction pipeline |

## Utility Module

| File | Description |
|------|-------------|
| [prompt_library.py](./prompt_library.py) | Reusable prompt templates, few-shot helpers, format enforcement |

## Exercises

After finishing the notebooks, solidify your skills with [exercises.py](./exercises.py) — 10 exercises covering API calls, conversations, prompt techniques, structured output, and a mini-project chatbot.

```bash
cd course/06-llm-apis-and-prompting
python exercises.py
```

## Mini-Project: Specialized Chatbot

By the end of this module you'll build a specialized chatbot that can:

- Use either OpenAI or Anthropic as the backend (switchable)
- Follow a system prompt that defines its personality and expertise
- Maintain multi-turn conversation history
- Return structured data when asked (JSON with Pydantic validation)
- Handle errors gracefully with retry logic
- Track token usage and estimated cost per conversation

Detailed instructions are in Exercise 10 and Notebook 04.

## External Resources

- [Anthropic Prompt Engineering Guide](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering) — the best prompt engineering guide on the internet, read this
- [OpenAI Cookbook](https://cookbook.openai.com/) — practical examples and patterns
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference) — complete API documentation
- [Anthropic API Reference](https://docs.anthropic.com/en/api) — Claude API documentation
- [Instructor Library](https://python.useinstructor.com/) — structured output from LLMs with automatic retries
- [Pydantic Docs](https://docs.pydantic.dev/) — data validation library used for structured output

## Key Takeaways

- **OpenAI and Anthropic have different API ergonomics** — learn both, abstract behind a common interface.
- **Prompt engineering is the highest-leverage skill** — small prompt changes create huge output differences.
- **Few-shot examples are your best friend** — when in doubt, show the model what you want.
- **Chain-of-thought dramatically improves reasoning** — always use it for complex tasks.
- **Always request structured output** — your app needs JSON, not prose. Use JSON mode, function calling, or Instructor.
- **Track your costs** — token usage adds up fast. Know what you're spending.
- **Handle errors and retries** — APIs fail. Rate limits hit. Build resilience from day one.

## Next Step

Now that you can call LLM APIs and engineer effective prompts, move on to [Module 07: Embeddings & Vectors](../07-embeddings-and-vectors/) to learn how to give your AI apps long-term memory and semantic search.
