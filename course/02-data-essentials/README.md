# Module 02: Data Essentials

**Duration**: 2-3 days | **Prerequisites**: Module 01 complete

You've learned Python syntax — now it's time to use it for what Python is actually famous for: working with data. This module introduces the three pillars of the Python data ecosystem: NumPy, Pandas, and Matplotlib. Every AI/ML pipeline starts with loading, cleaning, and understanding data, and these are the tools that make it possible.

## Learning Objectives

By the end of this module you will:

- Create and manipulate NumPy arrays with vectorized operations (no loops needed)
- Load, explore, filter, and transform data with Pandas DataFrames
- Create basic charts and visualizations with Matplotlib and Seaborn
- Understand the data workflow: load → explore → clean → analyze → visualize
- Complete a mini-project analyzing a real dataset end-to-end

## JS Analogies

| Python Tool | JS Mental Model |
|-------------|----------------|
| **NumPy** | Super-powered `TypedArray` — fixed-type arrays with built-in math on entire arrays at once |
| **Pandas** | Spreadsheets in code — imagine if `Array<Object>` had built-in `.filter()`, `.groupBy()`, `.join()`, and could read/write CSVs |
| **Matplotlib** | D3.js but simpler for basic charts — you trade D3's infinite flexibility for getting charts done in 3 lines |

## Notebooks

| # | Notebook | What You'll Learn |
|---|----------|-------------------|
| 1 | [01_numpy_basics.ipynb](./01_numpy_basics.ipynb) | Arrays, vectorization, indexing, reshaping, broadcasting |
| 2 | [02_pandas_basics.ipynb](./02_pandas_basics.ipynb) | DataFrames, loading CSVs, filtering, grouping, merging |
| 3 | [03_visualization.ipynb](./03_visualization.ipynb) | Matplotlib, Seaborn, histograms, scatter plots, heatmaps |

## Key Concepts Preview

| Concept | Why It Matters for AI |
|---------|----------------------|
| **Vectorized operations** | ML models process entire batches of data at once, not one item at a time |
| **DataFrames** | Every dataset you'll ever work with starts as a table of rows and columns |
| **Data cleaning** | Real data is messy — missing values, wrong types, duplicates. You'll clean data before every ML project |
| **Visualization** | You'll plot training curves, data distributions, confusion matrices, and embeddings throughout the course |

## Mini-Project

Analyze a real dataset end-to-end:
1. Load a CSV dataset with Pandas
2. Explore it (shape, types, missing values, distributions)
3. Clean it (handle nulls, fix types, remove outliers)
4. Ask questions and answer them with grouping and aggregation
5. Visualize your findings with at least 3 different chart types
6. Export your cleaned dataset to a new CSV

The exercises file walks you through this step by step.

## Next Step

After completing all notebooks and exercises, move on to [Module 03: ML Intuition](../03-ml-intuition/).
