# AI Engineering Course for JavaScript Developers

A hands-on, code-first course that takes you from JavaScript developer to AI engineer in ~8 weeks. Every concept is taught through runnable Python code with line-by-line explanations, and early modules include side-by-side JavaScript comparisons so everything clicks fast.

## Who This Is For

- You have solid JavaScript experience (frontend and/or backend)
- You want to build AI-powered applications, not just use ChatGPT
- You learn best by writing code, not watching lectures
- You want to understand enough theory to make good engineering decisions

## Course Map

| # | Module | What You'll Build | Duration |
|---|--------|-------------------|----------|
| 00 | [Setup](./00-setup/) | Development environment | 1-2 hours |
| 01 | [Python for JS Devs](./01-python-for-js-devs/) | CLI tool that calls an API | 3-4 days |
| 02 | [Data Essentials](./02-data-essentials/) | Dataset analysis project | 2-3 days |
| 03 | [ML Intuition](./03-ml-intuition/) | Salary predictor | 2-3 days |
| 03b | [fast.ai Lite](./03b-fastai-lite/) | Custom image/text classifier | 3-4 days |
| 04 | [Text & NLP Basics](./04-text-and-nlp-basics/) | Sentiment analyzer | 2-3 days |
| 05 | [Understanding LLMs](./05-understanding-llms/) | Local model comparison | 3-4 days |
| 06 | [LLM APIs & Prompting](./06-llm-apis-and-prompting/) | Specialized chatbot | 4-5 days |
| 07 | [Embeddings & Vectors](./07-embeddings-and-vectors/) | Semantic search engine | 3-4 days |
| 08 | [RAG Applications](./08-rag-applications/) | "Chat with your docs" app | 4-5 days |
| 09 | [AI Agents](./09-ai-agents/) | Web-searching AI agent | 4-5 days |
| 10 | [Production AI Apps](./10-production-ai-apps/) | Full-stack AI application | 4-5 days |

**Total: ~8 weeks** (at ~2-3 hours/day)

## How to Use This Course

1. **Start with Module 00** to set up your environment
2. **Work through modules in order** -- each one builds on the previous
3. **Run every code cell** -- don't just read, execute and experiment
4. **Do the exercises** -- each module has an **exercises.ipynb** notebook with full task descriptions (markdown) and code cells for you to implement; run the test cell at the end to check your work (you can also run `python exercises.py` from the module folder)
5. **Build the mini-projects** -- these go in your portfolio

## Quick Start

```bash
cd /Users/ahsan/Projects/sys-setup/course

# Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install all dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook
```

## Prerequisites

- Python 3.10+ installed (see the project's root Makefile: `make install-python`)
- Basic terminal comfort
- A code editor (Cursor / VS Code recommended)
- Curiosity and willingness to experiment

## External Resources (Use Alongside the Course)

- [Andrej Karpathy's YouTube](https://www.youtube.com/@AndrejKarpathy) -- best AI explainer alive
- [3Blue1Brown Neural Networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) -- visual math intuition
- [fast.ai Course](https://course.fast.ai/) -- Lessons 1-3 recommended
- [Anthropic Prompt Engineering Guide](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering)
- [OpenAI Cookbook](https://cookbook.openai.com/)
- [LangChain Docs](https://python.langchain.com/)
- [Hugging Face](https://huggingface.co/) -- models, datasets, community
- [Kaggle](https://www.kaggle.com/) -- datasets and practice competitions
