"""
Module 04 Exercises: Text & NLP Basics
======================================

8 exercises covering text processing, tokenization, embeddings, and HuggingFace:
  - Build a text cleaning pipeline (1)
  - Tokenize and count word frequencies (2)
  - Find similar words using pretrained embeddings (3)
  - Use HuggingFace pipeline for sentiment analysis (4)
  - Zero-shot classification on custom categories (5)
  - Compare different sentiment models (6)
  - Build a simple text search using TF-IDF (7)
  - Create a text preprocessing class (8)

Each exercise has:
  - A docstring explaining what to build
  - A function stub for you to fill in
  - Test guidance

Instructions:
  1. Read each docstring carefully
  2. Replace the `pass` with your implementation
  3. Run this file: python exercises.py
  4. Exercises 1-2, 7-8 run here; exercises 3-6 print guidance (need model downloads)

Tips:
  - Review the relevant notebook section if stuck
  - Exercises build on each other — do them in order
  - Exercises marked [MODELS] need HuggingFace or gensim models downloaded
"""

import re
import string
from collections import Counter

import numpy as np
import pandas as pd
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================================
# Exercise 1: Build a Text Cleaning Pipeline
# ============================================================================

def clean_text(text):
    """
    Build a function that cleans raw text for NLP processing.

    Your pipeline should perform these steps IN ORDER:
      1. Convert to lowercase
      2. Remove HTML tags (e.g., <p>, <b>, </a>)
      3. Remove URLs (http:// or https:// or www.)
      4. Remove @mentions (e.g., @username)
      5. Remove #hashtags (e.g., #topic)
      6. Remove punctuation and special characters (keep letters, numbers, spaces)
      7. Remove numbers/digits
      8. Collapse multiple spaces into one and strip leading/trailing whitespace

    Args:
      text (str): Raw text input, potentially messy

    Returns:
      str: Cleaned text ready for tokenization

    Example:
      >>> clean_text("OMG @user check <b>http://link.com</b> #amazing!!!")
      'omg check amazing'

    Hints:
      - Use re.sub() for each regex pattern
      - r'<[^>]+>' matches HTML tags
      - r'http\S+|www\.\S+' matches URLs
      - r'[^a-z\s]' removes anything that's not a lowercase letter or space
    """
    pass


# ============================================================================
# Exercise 2: Tokenize and Count Word Frequencies
# ============================================================================

def word_frequencies(texts, top_n=10, remove_stops=True):
    """
    Tokenize a list of texts and return the most common words.

    Steps:
      1. Clean each text using your clean_text() function from Exercise 1
      2. Tokenize each cleaned text using nltk.word_tokenize()
      3. Optionally remove stopwords (use NLTK English stopwords)
      4. Count word frequencies across ALL texts
      5. Return the top_n most common words

    Args:
      texts (list[str]): List of text strings to analyze
      top_n (int): Number of top words to return (default 10)
      remove_stops (bool): Whether to remove stopwords (default True)

    Returns:
      list[tuple]: List of (word, count) tuples, sorted by count descending

    Example:
      >>> word_frequencies(["I love Python", "I love coding in Python"], top_n=3)
      [('love', 2), ('python', 2), ('coding', 1)]

    Hints:
      - collections.Counter has a .most_common(n) method
      - stopwords.words('english') returns a list — convert to set for speed
      - Flatten all tokens into one list before counting
    """
    pass


# ============================================================================
# Exercise 3: Find Similar Words Using Pretrained Embeddings
# ============================================================================

def find_similar_words(word, top_n=5):
    """
    Load pretrained word vectors and find the most similar words.

    Steps:
      1. Load pretrained vectors: gensim.downloader.load('glove-wiki-gigaword-100')
      2. Use model.most_similar(word, topn=top_n) to find neighbors
      3. Return the results as a list of (word, similarity_score) tuples

    Args:
      word (str): The query word to find similar words for
      top_n (int): Number of similar words to return (default 5)

    Returns:
      list[tuple]: List of (similar_word, score) tuples

    Example:
      >>> find_similar_words('king', top_n=3)
      [('queen', 0.75), ('prince', 0.71), ('monarch', 0.68)]

    Bonus:
      Also try word analogies:
        model.most_similar(positive=['king', 'woman'], negative=['man'], topn=1)

    [MODELS] This exercise requires gensim and a model download.
    """
    pass


# ============================================================================
# Exercise 4: Use HuggingFace Pipeline for Sentiment Analysis
# ============================================================================

def analyze_sentiments(texts):
    """
    Use HuggingFace's pipeline to analyze sentiment of multiple texts.

    Steps:
      1. Create a sentiment pipeline: pipeline('sentiment-analysis')
      2. Run each text through the pipeline
      3. Return a list of dicts with 'text', 'label', and 'score' keys

    Args:
      texts (list[str]): List of texts to analyze

    Returns:
      list[dict]: Each dict has {'text': str, 'label': str, 'score': float}

    Example:
      >>> analyze_sentiments(["I love this!", "This is terrible."])
      [
        {'text': 'I love this!', 'label': 'POSITIVE', 'score': 0.9998},
        {'text': 'This is terrible.', 'label': 'NEGATIVE', 'score': 0.9997}
      ]

    Hints:
      - from transformers import pipeline
      - pipeline() returns a list with one dict per input
      - Access result[0]['label'] and result[0]['score']

    [MODELS] This exercise requires the transformers library and model download.
    """
    pass


# ============================================================================
# Exercise 5: Zero-Shot Classification on Custom Categories
# ============================================================================

def classify_texts(texts, categories):
    """
    Classify texts into custom categories using zero-shot classification.

    Steps:
      1. Create a classifier: pipeline('zero-shot-classification')
      2. For each text, classify against the given categories
      3. Return the top category and its score for each text

    Args:
      texts (list[str]): List of texts to classify
      categories (list[str]): List of category labels

    Returns:
      list[dict]: Each dict has {'text': str, 'category': str, 'score': float}

    Example:
      >>> classify_texts(
      ...     ["The stock market rose 5%", "The Lakers won the championship"],
      ...     ["finance", "sports", "technology"]
      ... )
      [
        {'text': 'The stock market rose 5%', 'category': 'finance', 'score': 0.97},
        {'text': 'The Lakers won the championship', 'category': 'sports', 'score': 0.98}
      ]

    Hints:
      - classifier(text, candidate_labels=categories)
      - result['labels'][0] is the top category
      - result['scores'][0] is the top score

    [MODELS] This exercise requires the transformers library and model download.
    """
    pass


# ============================================================================
# Exercise 6: Compare Different Sentiment Models
# ============================================================================

def compare_sentiment_models(texts):
    """
    Compare two different HuggingFace sentiment models on the same texts.

    Steps:
      1. Create model A: pipeline('sentiment-analysis')  (default)
      2. Create model B: pipeline('sentiment-analysis',
           model='nlptown/bert-base-multilingual-uncased-sentiment')
      3. Run both models on each text
      4. Return comparison results

    Args:
      texts (list[str]): Texts to analyze with both models

    Returns:
      list[dict]: Each dict has:
        {
          'text': str,
          'model_a': {'label': str, 'score': float},
          'model_b': {'label': str, 'score': float}
        }

    Example:
      >>> compare_sentiment_models(["Great product!"])
      [{
        'text': 'Great product!',
        'model_a': {'label': 'POSITIVE', 'score': 0.9998},
        'model_b': {'label': '5 stars', 'score': 0.7234}
      }]

    Note: Model A outputs POSITIVE/NEGATIVE, Model B outputs 1-5 stars.
    Different models have different label schemes!

    [MODELS] This exercise requires the transformers library and model downloads.
    """
    pass


# ============================================================================
# Exercise 7: Build a Simple Text Search Using TF-IDF
# ============================================================================

def tfidf_search(corpus, query, top_n=3):
    """
    Build a simple text search engine using TF-IDF similarity.

    Steps:
      1. Create a TfidfVectorizer and fit it on the corpus
      2. Transform the corpus into TF-IDF vectors
      3. Transform the query into a TF-IDF vector (using the same vectorizer)
      4. Compute cosine similarity between the query and every document
      5. Return the top_n most relevant documents, ranked by similarity

    Args:
      corpus (list[str]): List of documents to search through
      query (str): The search query
      top_n (int): Number of results to return (default 3)

    Returns:
      list[dict]: Each dict has {'document': str, 'score': float, 'rank': int}

    Example:
      >>> corpus = ["Python is great for AI", "JavaScript runs in browsers",
      ...           "Machine learning uses Python"]
      >>> tfidf_search(corpus, "Python machine learning", top_n=2)
      [
        {'rank': 1, 'document': 'Machine learning uses Python', 'score': 0.82},
        {'rank': 2, 'document': 'Python is great for AI', 'score': 0.45}
      ]

    Hints:
      - vectorizer.transform([query]) transforms the query (don't re-fit!)
      - cosine_similarity returns a matrix — you want the first row
      - np.argsort() returns indices that would sort an array
    """
    pass


# ============================================================================
# Exercise 8: Create a Text Preprocessing Class
# ============================================================================

class TextPreprocessor:
    """
    A reusable, configurable text preprocessing class.

    Build a class that encapsulates the entire text cleaning and vectorization
    pipeline from Notebook 01. It should be configurable (what steps to apply)
    and reusable (fit on training data, transform new data).

    Steps to implement:
      1. __init__: Store configuration options and initialize tools
      2. clean: Apply text cleaning (regex patterns)
      3. tokenize: Split into tokens, optionally remove stopwords
      4. process: Full pipeline — clean + tokenize + optional lemmatize
      5. fit_transform: Fit TF-IDF on a corpus and return vectors
      6. transform: Transform new text using the fitted vectorizer
      7. get_top_terms: Return the most important terms per document

    Args for __init__:
      remove_stopwords (bool): Whether to remove stopwords (default True)
      lemmatize (bool): Whether to lemmatize tokens (default True)
      max_features (int): Max vocabulary size for TF-IDF (default 5000)

    Example:
      >>> preprocessor = TextPreprocessor(remove_stopwords=True, lemmatize=True)
      >>> texts = ["I love NLP!", "Text processing is fun"]
      >>> vectors = preprocessor.fit_transform(texts)
      >>> vectors.shape
      (2, n_features)
      >>> preprocessor.get_top_terms(0, n=3)
      [('love', 0.71), ('nlp', 0.71)]

    Hints:
      - Use your clean_text() and word_frequencies() functions as a base
      - TfidfVectorizer accepts a custom tokenizer function via the
        `tokenizer` parameter, or you can preprocess texts before fitting
      - Store the fitted vectorizer as self.vectorizer for transform()
    """

    def __init__(self, remove_stopwords=True, lemmatize=True, max_features=5000):
        pass

    def clean(self, text):
        """Clean a single text string."""
        pass

    def tokenize(self, text):
        """Tokenize a cleaned text string into a list of tokens."""
        pass

    def process(self, text):
        """Full pipeline: clean → tokenize → rejoin."""
        pass

    def fit_transform(self, texts):
        """Fit TF-IDF on texts and return the vector matrix."""
        pass

    def transform(self, texts):
        """Transform new texts using the already-fitted vectorizer."""
        pass

    def get_top_terms(self, doc_index, n=5):
        """Get the top n TF-IDF terms for a document by index."""
        pass


# ============================================================================
# Test Runner
# ============================================================================

def run_tests():
    """Run basic tests for exercises that don't require model downloads."""

    print("=" * 60)
    print("Module 04 Exercise Tests")
    print("=" * 60)

    # test exercise 1: clean_text
    print("\n--- Exercise 1: Text Cleaning Pipeline ---")
    try:
        result = clean_text("OMG @user check <b>http://link.com</b> #amazing!!!")
        assert isinstance(result, str), "Should return a string"
        assert "<b>" not in result, "Should remove HTML tags"
        assert "http" not in result, "Should remove URLs"
        assert "@user" not in result, "Should remove mentions"
        assert "#amazing" not in result, "Should remove hashtags"
        assert result == result.lower(), "Should be lowercase"
        assert "  " not in result, "Should not have double spaces"
        print(f"  ✓ clean_text works: '{result}'")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    # test exercise 2: word_frequencies
    print("\n--- Exercise 2: Word Frequencies ---")
    try:
        texts = [
            "I love Python programming",
            "Python is great for AI and machine learning",
            "I love machine learning with Python",
        ]
        result = word_frequencies(texts, top_n=3, remove_stops=True)
        assert isinstance(result, list), "Should return a list"
        assert len(result) <= 3, "Should return at most top_n items"
        assert all(isinstance(t, tuple) and len(t) == 2 for t in result), \
            "Each item should be a (word, count) tuple"
        print(f"  ✓ word_frequencies works: {result}")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    # exercises 3-6: require model downloads
    print("\n--- Exercises 3-6: HuggingFace/Gensim Models ---")
    print("  ℹ These exercises require model downloads.")
    print("  Run them individually in a Jupyter notebook or Python REPL:")
    print("    Exercise 3: find_similar_words('king')")
    print("    Exercise 4: analyze_sentiments(['I love this!', 'Terrible!'])")
    print("    Exercise 5: classify_texts(['Stock rose 5%'], ['finance', 'sports'])")
    print("    Exercise 6: compare_sentiment_models(['Great product!'])")

    # test exercise 7: tfidf_search
    print("\n--- Exercise 7: TF-IDF Search ---")
    try:
        corpus = [
            "Python is great for machine learning and AI",
            "JavaScript is used for web development",
            "Machine learning models need training data",
            "React and Vue are JavaScript frameworks",
            "Deep learning is a subset of machine learning",
        ]
        results = tfidf_search(corpus, "machine learning Python", top_n=2)
        assert isinstance(results, list), "Should return a list"
        assert len(results) <= 2, "Should return at most top_n results"
        assert all('document' in r and 'score' in r and 'rank' in r
                    for r in results), "Each result needs document, score, rank"
        assert results[0]['rank'] == 1, "First result should be rank 1"
        print(f"  ✓ tfidf_search works:")
        for r in results:
            print(f"    #{r['rank']} [{r['score']:.3f}] {r['document'][:50]}")
    except (AssertionError, TypeError) as e:
        if isinstance(e, TypeError):
            print("  ✗ Not implemented yet (returns None)")
        else:
            print(f"  ✗ Failed: {e}")

    # test exercise 8: TextPreprocessor
    print("\n--- Exercise 8: TextPreprocessor Class ---")
    try:
        pp = TextPreprocessor(remove_stopwords=True, lemmatize=True)
        texts = [
            "The cats are running quickly through the garden!",
            "Machine learning models process large datasets efficiently.",
            "Natural language processing is a branch of AI.",
        ]
        vectors = pp.fit_transform(texts)
        assert vectors is not None, "fit_transform should return vectors"
        assert vectors.shape[0] == 3, "Should have 3 rows (one per document)"

        new_vectors = pp.transform(["AI and machine learning are related"])
        assert new_vectors is not None, "transform should return vectors"
        assert new_vectors.shape[0] == 1, "Should have 1 row"

        top = pp.get_top_terms(0, n=3)
        assert isinstance(top, list), "get_top_terms should return a list"
        print(f"  ✓ TextPreprocessor works:")
        print(f"    Vectors shape: {vectors.shape}")
        print(f"    Top terms (doc 0): {top}")
    except (AssertionError, TypeError, AttributeError) as e:
        if isinstance(e, (TypeError, AttributeError)):
            print("  ✗ Not implemented yet")
        else:
            print(f"  ✗ Failed: {e}")

    print("\n" + "=" * 60)
    print("Done! Implement the stubs and re-run to see tests pass.")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
