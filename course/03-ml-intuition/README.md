# Module 03: ML Intuition

Build your first machine learning models. No math derivations — just code, visuals, and plain-English explanations.

**Duration**: 2-3 days
**Prerequisites**: [Module 02 — Data Essentials](../02-data-essentials/)

## What You'll Learn

1. What machine learning actually is (and isn't)
2. When to use ML vs. regular code
3. Train models with scikit-learn
4. Evaluate whether a model is any good
5. Avoid common beginner mistakes (overfitting, bad metrics)

## Philosophy

**No math derivations.** Every concept is explained through code you can run and visuals you can see.

The core idea: **ML = teaching computers to find patterns in data by showing examples.**

If you've ever written a complex `if/else` chain to categorize something — like sorting support tickets by priority or deciding which users might churn — ML automates that by learning the rules from data instead of you hand-coding them.

```
// Traditional programming (JS)
function classifyEmail(email) {
  if (email.includes("viagra")) return "spam";
  if (email.includes("prince")) return "spam";
  if (email.includes("lottery")) return "spam";
  // ... 200 more rules you wrote by hand
  return "not_spam";
}

# Machine learning (Python)
model.fit(emails, labels)          # show it thousands of examples
prediction = model.predict(email)  # it figures out the rules itself
```

## Notebooks

| # | Notebook | What You'll Build |
|---|----------|-------------------|
| 1 | [What is ML?](./01_what_is_ml.ipynb) | Mental model for how ML works |
| 2 | [Scikit-learn Quickstart](./02_sklearn_quickstart.ipynb) | Salary predictor (regression + classification) |
| 3 | [Model Evaluation](./03_model_evaluation.ipynb) | Evaluate and compare models properly |

## Exercises

After finishing the notebooks, solidify your understanding with [exercises.py](./exercises.py) — 8 exercises covering the full ML workflow.

```bash
cd course/03-ml-intuition
python exercises.py
```

## Mini-Project: Salary Predictor

By the end of this module you'll have a working salary predictor that:
- Takes years of experience, education level, and city as inputs
- Predicts expected salary
- Was trained on data, not hand-written rules
- Has been properly evaluated with train/test splits and multiple metrics

## Key Takeaways

- **ML is pattern recognition**, not magic. It finds relationships in data.
- **scikit-learn makes it simple**: `model.fit(X, y)` → `model.predict(X_new)` — every model uses this same API.
- **Always evaluate on data the model hasn't seen** (test set). Training accuracy is meaningless.
- **Pick the right metric** for your problem. Accuracy alone can be misleading.

## Next Step

Once you're comfortable training and evaluating models, move on to [Module 03b: fast.ai Lite](../03b-fastai-lite/) to build image and text classifiers with minimal code.
