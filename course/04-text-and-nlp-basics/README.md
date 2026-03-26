# Module 04: Text & NLP Basics

Learn how machines process human language — from raw strings to meaningful numbers. You'll build a sentiment analyzer using HuggingFace's pretrained models and understand the text processing pipeline that powers every LLM application.

**Duration**: 2-3 days
**Prerequisites**: [Module 03b — fast.ai Lite](../03b-fastai-lite/)

## What You'll Learn

1. Text cleaning, tokenization, and preprocessing pipelines
2. How words become numbers: from bag-of-words to TF-IDF
3. Word embeddings intuition — words as coordinates in meaning space
4. Using HuggingFace's pretrained models for real NLP tasks
5. Zero-shot classification, sentiment analysis, and text generation
6. The bridge from classical NLP to modern LLMs

## Why This Matters

> Every LLM, every RAG system, every AI text app starts with processing text. Understanding tokenization and embeddings is the foundation for everything that follows.

When you call `pipeline("sentiment-analysis")("I love this!")`, dozens of concepts work together: tokenization breaks the text into subwords, an embedding layer maps tokens to vectors, transformer layers process those vectors, and a classification head produces the final label. This module gives you an understanding of each piece.

```
Raw Text → Clean Text → Tokens → Numbers → Model → Prediction
   ↑                       ↑        ↑
   Module 04             Module 04   Modules 05-06
```

## Notebooks

| # | Notebook | What You'll Build |
|---|----------|-------------------|
| 1 | [Text Processing](./01_text_processing.ipynb) | Reusable text cleaning pipeline |
| 2 | [Word Embeddings](./02_word_embeddings.ipynb) | Embedding explorer with visualization |
| 3 | [HuggingFace Intro](./03_huggingface_intro.ipynb) | Multi-task NLP app with pretrained models |

## Exercises

After finishing the notebooks, solidify your understanding with [exercises.py](./exercises.py) — 8 exercises covering text cleaning, tokenization, embeddings, and HuggingFace pipelines.

```bash
cd course/04-text-and-nlp-basics
python exercises.py
```

## Mini-Project: Sentiment Analyzer

By the end of this module you'll build a sentiment analyzer using HuggingFace that can:

- Classify text as positive, negative, or neutral
- Compare results across different pretrained models
- Handle messy real-world text (tweets, reviews, comments)
- Extend to zero-shot topic classification

Detailed instructions are in Notebook 03.

## External Resources

- [HuggingFace NLP Course](https://huggingface.co/learn/nlp-course) — Chapters 1-3
- [Jay Alammar's Illustrated Word2Vec](https://jalammar.github.io/illustrated-word2vec/) — best visual explanation
- [3Blue1Brown: Word Embeddings](https://www.youtube.com/watch?v=wjZofJX0v4M) — visual intuition
- [NLTK Book](https://www.nltk.org/book/) — Chapters 1-3 for reference
- [Andrej Karpathy: Let's build GPT tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) — deep dive on BPE

## Key Takeaways

- **Text is messy** — cleaning and normalization are essential before any NLP task.
- **Tokenization is not just splitting by spaces** — subword tokenization (BPE) is what LLMs actually use.
- **Embeddings are the bridge** between human language and machine math — similar meanings map to nearby points.
- **HuggingFace is the ecosystem** — 500K+ pretrained models you can use in one line of code.
- **You don't need to train models** to do powerful NLP — pretrained models handle most tasks out of the box.

## Next Step

With text processing and pretrained models under your belt, move on to [Module 05: Understanding LLMs](../05-understanding-llms/) to learn how large language models actually work from the inside.
