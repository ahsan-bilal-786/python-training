# Module 03b: fast.ai Lite

A lightweight introduction to fast.ai — just enough to understand model training and fine-tuning. You'll train image and text classifiers with remarkably little code.

**Duration**: 3-4 days
**Prerequisites**: [Module 03 — ML Intuition](../03-ml-intuition/)

## What You'll Learn

1. fast.ai's top-down philosophy: start with working code, understand later
2. Train an image classifier in 5 lines of code
3. Train a text classifier using transfer learning
4. Understand fine-tuning and why pretrained models are so powerful
5. Know when to use fast.ai vs. an LLM API

## Why fast.ai?

fast.ai lets you train world-class models in 5 lines of code. The library handles the complexity so you can focus on the problem.

Built on PyTorch by Jeremy Howard, fast.ai is designed to make deep learning accessible without dumbing it down. The philosophy is **top-down**: start with working code that solves a real problem, then peel back the layers to understand what's happening underneath.

```
# sklearn (you already know this)
model = RandomForestClassifier()
model.fit(X_train, y_train)

# fast.ai (same idea, but for deep learning)
learn = vision_learner(dls, resnet34, metrics=error_rate)
learn.fine_tune(3)
```

## When You'll Use This

Fine-tuning small models for specific classification tasks when an LLM API is overkill or too expensive. Examples:

- Classifying product images on an e-commerce site
- Sentiment analysis on customer reviews in a specific domain
- Sorting support tickets by category
- Content moderation (NSFW detection, spam filtering)

If you need a focused classifier that runs fast and costs nothing per request, fine-tuning a small model beats paying for API calls.

## Notebooks

| # | Notebook | What You'll Build |
|---|----------|-------------------|
| 1 | [fast.ai Vision](./01_fastai_vision.ipynb) | Image classifier (pets, MNIST, or custom) |
| 2 | [Text & Fine-Tuning](./02_fastai_text_and_finetuning.ipynb) | Text classifier + transfer learning deep dive |

## Exercises

After finishing the notebooks, solidify your understanding with [exercises.py](./exercises.py) — 6 exercises covering DataBlocks, training, evaluation, and export.

```bash
cd course/03b-fastai-lite
python exercises.py
```

Some exercises require Jupyter — the docstrings will tell you which ones.

## External Resources

Watch **Lessons 1-3** of the [fast.ai Practical Deep Learning Course](https://course.fast.ai/) alongside this module. Jeremy Howard explains things better than anyone — the videos are free and worth every minute.

- [fast.ai Course](https://course.fast.ai/) — Lessons 1-3
- [fast.ai Documentation](https://docs.fast.ai/)
- [Kaggle Datasets](https://www.kaggle.com/datasets) — find datasets for your mini-project

## Mini-Project: Train a Custom Classifier

By the end of this module you'll pick a dataset (from Kaggle or your own images), train a classifier, evaluate its performance, and export a model you can use in any Python application. Detailed instructions are in Notebook 02.

## Key Takeaways

- **fast.ai wraps PyTorch** and gives you high-level APIs that handle 90% of the boilerplate.
- **Transfer learning is the key insight**: pretrained models already have general knowledge — you just specialize them for your task.
- **The training loop is the same everywhere**: data → model → loss → optimizer → repeat.
- **5 lines of code** can genuinely produce state-of-the-art results for many tasks.

## Next Step

Once you understand training and fine-tuning, move on to [Module 04: Text & NLP Basics](../04-text-and-nlp-basics/) to dive deeper into how machines process language.
