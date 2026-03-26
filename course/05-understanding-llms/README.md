# Module 05: Understanding LLMs

Learn how large language models actually work — at an intuition level. No calculus, no matrix math, just deep understanding of the architecture, concepts, and trade-offs that every AI engineer needs to make good decisions. You'll run local models with Ollama and compare their behavior firsthand.

**Duration**: 3-4 days
**Prerequisites**: [Module 04 — Text & NLP Basics](../04-text-and-nlp-basics/)

## What You'll Learn

1. The transformer architecture — what attention is and why it matters (intuition, not math)
2. Tokens and context windows — how LLMs actually see your text
3. Temperature, top-p, and other sampling parameters — controlling model output
4. The training pipeline — pre-training, fine-tuning, and RLHF
5. Major model families — GPT, Claude, Llama, Gemini, Mistral
6. Running local models with Ollama — privacy, speed, and zero API costs

## Why This Matters

> You don't need to build a transformer from scratch. But you DO need to understand how they work so you can debug weird outputs, choose the right model, set the right parameters, and explain trade-offs to your team.

When you set `temperature=0.7` or hit a context window limit or wonder why your prompt works with GPT-4 but not Llama — the concepts in this module give you the mental model to reason about it.

```
Your Prompt → Tokens → Transformer Layers (Attention!) → Logits → Sampling → Output Tokens → Response
  ↑                        ↑                                         ↑
  Module 04              Module 05                                Module 05
```

## Notebooks

| # | Notebook | What You'll Build |
|---|----------|-------------------|
| 1 | [Transformer Intuition](./01_transformer_intuition.ipynb) | Mental model of how LLMs work |
| 2 | [Exploring GPT Models](./02_exploring_gpt_models.ipynb) | Tokenizer explorer and parameter playground |
| 3 | [Local LLMs](./03_local_llms.ipynb) | Local model comparison tool with Ollama |

## Exercises

After finishing the notebooks, solidify your understanding with [exercises.py](./exercises.py) — 8 exercises covering tokenization, cost estimation, temperature, and local model interaction.

```bash
cd course/05-understanding-llms
python exercises.py
```

## Mini-Project: Local Model Playground

By the end of this module you'll build a local model comparison tool that can:

- Chat with any Ollama model from Python
- Compare responses from different models side by side
- Test the effect of temperature and other parameters
- Log conversations with timing and token counts

Detailed instructions are in Notebook 03.

## External Resources

- [Andrej Karpathy: Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) — the single best 1-hour overview of LLMs, watch this first
- [3Blue1Brown: Neural Networks playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) — visual intuition for the math underneath
- [Jay Alammar: The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — best visual explanation of the architecture
- [Andrej Karpathy: Let's build GPT from scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY) — if you want to go deeper
- [Ollama Documentation](https://ollama.ai) — running local models
- [Hugging Face Model Hub](https://huggingface.co/models) — explore thousands of open models

## Key Takeaways

- **LLMs are next-token predictors** — everything else (chat, code, reasoning) emerges from this one ability.
- **Tokens ≠ words** — models see subword pieces, and you pay per token. Understanding tokenization is essential.
- **Attention is the secret sauce** — it lets each token figure out which other tokens matter for the prediction.
- **Temperature controls randomness** — 0 is deterministic, 1 is creative, >1 is chaotic.
- **Bigger isn't always better** — a well-chosen 7B model can beat a 70B model on specific tasks. Know the trade-offs.
- **Local models are powerful** — Ollama lets you run capable models on your machine with zero API costs.

## Next Step

Now that you understand how LLMs work under the hood, move on to [Module 06: LLM APIs & Prompting](../06-llm-apis-and-prompting/) to learn how to build real applications with OpenAI, Anthropic, and other LLM APIs.
