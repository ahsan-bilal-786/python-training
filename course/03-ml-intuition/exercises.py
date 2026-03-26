"""
Module 03 Exercises: ML Intuition
=================================

8 exercises covering the full ML workflow:
  - Dataset creation and splitting (1-2)
  - Training regression and classification models (3-4)
  - Manual metric calculation (5)
  - Cross-validation (6)
  - Model comparison (7)
  - End-to-end pipeline (8)

Each exercise has:
  - A docstring explaining what to build
  - The equivalent JS behavior for reference
  - A function stub for you to fill in

Instructions:
  1. Read each docstring carefully
  2. Replace the `pass` with your implementation
  3. Run this file: python exercises.py
  4. All 8 checks should print PASS

Tips:
  - All sklearn models use the same API: model.fit(X, y) → model.predict(X)
  - If stuck, revisit the relevant notebook section
  - The test runner uses fixed random_state=42 for reproducibility
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


# ============================================================================
# Exercise 1: Create and Split a Dataset
# ============================================================================

def create_and_split():
    """
    Create a synthetic dataset and split it into train/test sets.

    Steps:
      1. Use np.random.seed(42) for reproducibility
      2. Create X: 200 random samples with 3 features (use np.random.rand)
      3. Create y: a target that equals 2*X[:,0] + 3*X[:,1] - X[:,2] + noise
         (noise = np.random.normal(0, 0.1, 200))
      4. Split into 80% train, 20% test with random_state=42

    JS equivalent behavior:
      const data = Array.from({length: 200}, () => ({
        x1: Math.random(), x2: Math.random(), x3: Math.random()
      }));
      const y = data.map(d => 2*d.x1 + 3*d.x2 - d.x3 + noise());

    Returns:
      (X_train, X_test, y_train, y_test)

    Hints: np.random.rand(rows, cols), train_test_split(..., test_size=0.2)
    """
    pass


# ============================================================================
# Exercise 2: Train a Linear Regression Model
# ============================================================================

def train_linear_regression(X_train, y_train, X_test):
    """
    Train a LinearRegression model and return predictions on the test set.

    Steps:
      1. Create a LinearRegression model
      2. Fit it on X_train, y_train
      3. Predict on X_test
      4. Return a tuple of (model, predictions)

    JS equivalent behavior:
      const model = new LinearRegression();
      model.fit(X_train, y_train);
      const predictions = model.predict(X_test);

    Returns:
      (trained_model, predictions_array)

    Hints: LinearRegression(), model.fit(), model.predict()
    """
    pass


# ============================================================================
# Exercise 3: Train a Classifier
# ============================================================================

def train_classifier():
    """
    Create a classification dataset, train a RandomForestClassifier, and
    return the accuracy on the test set.

    Steps:
      1. Use np.random.seed(42)
      2. Create 300 samples with 4 features (np.random.randn)
      3. Create labels: y = 1 if (X[:,0] + X[:,1]) > 0 else 0
         (hint: use .astype(int) to convert boolean to 0/1)
      4. Split 80/20 with random_state=42
      5. Train a RandomForestClassifier(n_estimators=50, random_state=42)
      6. Return accuracy on the test set

    JS equivalent behavior:
      const accurate = predictions.filter((p, i) => p === actual[i]).length
        / actual.length;

    Returns:
      accuracy (float between 0 and 1)

    Hints: RandomForestClassifier(), accuracy_score()
    """
    pass


# ============================================================================
# Exercise 4: Calculate Precision and Recall Manually
# ============================================================================

def manual_precision_recall(y_true, y_pred):
    """
    Calculate precision and recall WITHOUT using sklearn's functions.
    This helps you understand what the metrics actually compute.

    Definitions:
      - True Positive (TP):  predicted 1, actually 1
      - False Positive (FP): predicted 1, actually 0
      - False Negative (FN): predicted 0, actually 1
      - Precision = TP / (TP + FP)
      - Recall    = TP / (TP + FN)

    JS equivalent behavior:
      const tp = predictions.filter((p, i) => p === 1 && actual[i] === 1).length;
      const fp = predictions.filter((p, i) => p === 1 && actual[i] === 0).length;
      const fn = predictions.filter((p, i) => p === 0 && actual[i] === 1).length;
      const precision = tp / (tp + fp);
      const recall = tp / (tp + fn);

    Args:
      y_true: numpy array of actual labels (0 or 1)
      y_pred: numpy array of predicted labels (0 or 1)

    Returns:
      (precision, recall) as a tuple of floats

    Hints: np.sum(), boolean indexing with & operator
    """
    pass


# ============================================================================
# Exercise 5: Use Cross-Validation
# ============================================================================

def cross_validate_model():
    """
    Use 5-fold cross-validation to evaluate a LinearRegression model.

    Steps:
      1. Use np.random.seed(42)
      2. Create X: 200 samples, 2 features (np.random.rand)
      3. Create y: 5*X[:,0] + 2*X[:,1] + noise (noise = normal(0, 0.5, 200))
      4. Run 5-fold cross-validation with scoring="r2"
      5. Return a tuple of (mean_score, std_score)

    JS equivalent behavior:
      No clean JS equivalent — you'd manually loop and average.

    Returns:
      (mean_r2, std_r2) — both floats

    Hints: cross_val_score(model, X, y, cv=5, scoring="r2")
    """
    pass


# ============================================================================
# Exercise 6: Compare Two Models
# ============================================================================

def compare_models():
    """
    Compare LinearRegression vs RandomForestRegressor using cross-validation.

    Steps:
      1. Use np.random.seed(42)
      2. Create X: 300 samples, 3 features (np.random.rand)
      3. Create y: X[:,0]**2 + 2*X[:,1] + 0.5*X[:,2] + noise(0, 0.3, 300)
         (Note: the squared term makes this non-linear!)
      4. Run 5-fold CV (scoring="r2") for both:
         - LinearRegression()
         - RandomForestRegressor(n_estimators=50, random_state=42)
      5. Return a dict with model names as keys and mean R² as values

    Returns:
      {"Linear Regression": mean_r2, "Random Forest": mean_r2}

    Hints: cross_val_score(), .mean()
    """
    pass


# ============================================================================
# Exercise 7: Feature Scaling Pipeline
# ============================================================================

def scaling_experiment():
    """
    Demonstrate that feature scaling improves KNN performance when features
    have very different scales.

    Steps:
      1. Use np.random.seed(42)
      2. Create 200 samples with 2 features:
         - feature_1: np.random.normal(50, 10, 200)    (range ~20-80)
         - feature_2: np.random.normal(5000, 1000, 200) (range ~2000-8000)
      3. Create labels: y = 1 if feature_1 > 50 else 0 (convert to int)
      4. Split 80/20 with random_state=42
      5. Train KNeighborsClassifier(n_neighbors=5) WITHOUT scaling
         → get accuracy_no_scale
      6. Scale features with StandardScaler (fit_transform on train,
         transform on test), train same KNN → get accuracy_scaled
      7. Return (accuracy_no_scale, accuracy_scaled)

    Returns:
      (accuracy_without_scaling, accuracy_with_scaling)

    Hints: StandardScaler(), fit_transform() on train, transform() on test
    """
    from sklearn.neighbors import KNeighborsClassifier
    pass


# ============================================================================
# Exercise 8: End-to-End ML Pipeline
# ============================================================================

def end_to_end_pipeline():
    """
    Build a complete ML pipeline: create data, explore, train, evaluate.

    Steps:
      1. Use np.random.seed(42)
      2. Create a dataset of 400 "houses":
         - sqft: np.random.uniform(500, 3000, 400)
         - bedrooms: np.random.randint(1, 6, 400)
         - age: np.random.uniform(0, 50, 400)
         - price = 50 + 0.1*sqft + 10*bedrooms - 0.5*age + noise(0, 20, 400)
      3. Put into a DataFrame with columns: sqft, bedrooms, age, price
      4. Split features (sqft, bedrooms, age) and label (price): 80/20, random_state=42
      5. Train three models:
         - LinearRegression()
         - DecisionTreeRegressor(max_depth=5, random_state=42)   (import at top)
         - RandomForestRegressor(n_estimators=100, random_state=42)
      6. Compute R² on the test set for each
      7. Return a dict: {"Linear Regression": r2, "Decision Tree": r2, "Random Forest": r2}

    Returns:
      dict with model names as keys and test R² scores as values

    Hints: model.score(X_test, y_test) returns R²
    """
    from sklearn.tree import DecisionTreeRegressor
    pass


# ============================================================================
# Test Runner
# ============================================================================

def run_tests():
    """Run all exercise checks and report pass/fail."""
    results = []
    total = 8

    def check(exercise_num, description, condition):
        status = "PASS" if condition else "FAIL"
        results.append((exercise_num, description, status))
        icon = "✅" if condition else "❌"
        print(f"  {icon} Exercise {exercise_num}: {description} — {status}")

    print("\n" + "=" * 60)
    print("  Module 03 Exercise Results")
    print("=" * 60 + "\n")

    # --- Exercise 1: Create and Split ---
    try:
        X_train, X_test, y_train, y_test = create_and_split()
        check(1, "Create and split dataset",
              X_train.shape == (160, 3)
              and X_test.shape == (40, 3)
              and len(y_train) == 160
              and len(y_test) == 40)
    except Exception as e:
        check(1, f"Create and split (Error: {e})", False)

    # --- Exercise 2: Linear Regression ---
    try:
        X_train, X_test, y_train, y_test = create_and_split()
        model, preds = train_linear_regression(X_train, y_train, X_test)
        r2 = r2_score(y_test, preds)
        check(2, "Train linear regression (R² > 0.9)",
              len(preds) == 40 and r2 > 0.9)
    except Exception as e:
        check(2, f"Linear regression (Error: {e})", False)

    # --- Exercise 3: Train Classifier ---
    try:
        acc = train_classifier()
        check(3, "Train classifier (accuracy > 0.8)",
              isinstance(acc, float) and acc > 0.8)
    except Exception as e:
        check(3, f"Train classifier (Error: {e})", False)

    # --- Exercise 4: Manual Precision/Recall ---
    try:
        y_true = np.array([1, 1, 1, 0, 0, 0, 1, 0, 1, 1])
        y_pred = np.array([1, 0, 1, 0, 1, 0, 1, 0, 0, 1])
        prec, rec = manual_precision_recall(y_true, y_pred)
        expected_tp = 4
        expected_fp = 1
        expected_fn = 2
        expected_prec = expected_tp / (expected_tp + expected_fp)
        expected_rec = expected_tp / (expected_tp + expected_fn)
        check(4, "Manual precision/recall calculation",
              abs(prec - expected_prec) < 0.01
              and abs(rec - expected_rec) < 0.01)
    except Exception as e:
        check(4, f"Precision/recall (Error: {e})", False)

    # --- Exercise 5: Cross-Validation ---
    try:
        mean_r2, std_r2 = cross_validate_model()
        check(5, "Cross-validation (mean R² > 0.9, std < 0.1)",
              mean_r2 > 0.9 and std_r2 < 0.1)
    except Exception as e:
        check(5, f"Cross-validation (Error: {e})", False)

    # --- Exercise 6: Compare Models ---
    try:
        comparison = compare_models()
        check(6, "Compare two models (RF beats LR on non-linear data)",
              "Linear Regression" in comparison
              and "Random Forest" in comparison
              and comparison["Random Forest"] > comparison["Linear Regression"])
    except Exception as e:
        check(6, f"Compare models (Error: {e})", False)

    # --- Exercise 7: Feature Scaling ---
    try:
        acc_no_scale, acc_scaled = scaling_experiment()
        check(7, "Scaling experiment (both accuracies valid)",
              0 <= acc_no_scale <= 1
              and 0 <= acc_scaled <= 1
              and isinstance(acc_no_scale, float)
              and isinstance(acc_scaled, float))
    except Exception as e:
        check(7, f"Scaling experiment (Error: {e})", False)

    # --- Exercise 8: End-to-End Pipeline ---
    try:
        results_dict = end_to_end_pipeline()
        check(8, "End-to-end pipeline (3 models, all R² > 0.5)",
              len(results_dict) == 3
              and all(v > 0.5 for v in results_dict.values())
              and "Linear Regression" in results_dict
              and "Random Forest" in results_dict)
    except Exception as e:
        check(8, f"End-to-end pipeline (Error: {e})", False)

    # --- Summary ---
    passed = sum(1 for _, _, s in results if s == "PASS")
    print(f"\n{'=' * 60}")
    print(f"  Score: {passed}/{total} exercises passed")
    if passed == total:
        print("  🎉 Perfect score! You've mastered Module 03!")
    elif passed >= 6:
        print("  👏 Great work! Review the ones you missed.")
    elif passed >= 4:
        print("  💪 Good start! Keep practicing.")
    else:
        print("  📚 Review the notebooks and try again. You've got this!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_tests()
