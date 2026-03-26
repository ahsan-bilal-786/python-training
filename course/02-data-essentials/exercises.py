"""
Module 02 Exercises: Data Essentials
====================================

10 exercises covering NumPy, Pandas, and visualization:
  - Array creation and manipulation (1-3)
  - Boolean indexing and aggregation (4-5)
  - DataFrame creation and filtering (6-7)
  - Data cleaning and grouping (8-9)
  - Visualization (10)

Each exercise has:
  - A docstring explaining what to build
  - The equivalent JS behavior for reference
  - A function stub for you to fill in

Instructions:
  1. Read each docstring carefully
  2. Replace the `pass` with your implementation
  3. Run this file: python exercises.py
  4. All 10 checks should print PASS

Tips:
  - import numpy as np and import pandas as pd are done for you
  - Use vectorized NumPy operations, not Python loops
  - If stuck, revisit the relevant notebook section
"""

import numpy as np
import pandas as pd


# ============================================================================
# Exercise 1: Create & Manipulate Arrays
# ============================================================================

def array_ops():
    """
    Create a 1D NumPy array of integers from 1 to 20 (inclusive), then return
    a tuple of three things:
      1. The array reversed
      2. The array reshaped to 4 rows x 5 columns
      3. The sum of all elements

    JS equivalent behavior:
      const arr = Array.from({length: 20}, (_, i) => i + 1);
      const reversed = [...arr].reverse();
      // No direct reshape in JS
      const total = arr.reduce((a, b) => a + b, 0);

    Returns:
      (reversed_array, reshaped_4x5, total_sum)

    Hints: np.arange(), [::-1], .reshape(), np.sum()
    """
    pass


# ============================================================================
# Exercise 2: Vectorized Math
# ============================================================================

def normalize_array(arr):
    """
    Normalize a NumPy array to the range [0, 1] using min-max normalization.
    Formula: (x - min) / (max - min)

    Do NOT use a Python loop — use vectorized NumPy operations.

    JS equivalent behavior:
      function normalize(arr) {
        const min = Math.min(...arr);
        const max = Math.max(...arr);
        return arr.map(x => (x - min) / (max - min));
      }

    Examples:
      normalize_array(np.array([10, 20, 30, 40, 50]))
      → array([0.  , 0.25, 0.5 , 0.75, 1.  ])

    Hints: np.min(), np.max(), element-wise operations
    """
    pass


# ============================================================================
# Exercise 3: Boolean Indexing
# ============================================================================

def filter_outliers(arr, low, high):
    """
    Return a new array containing only elements between `low` and `high`
    (inclusive on both ends). Use boolean indexing, not a loop.

    JS equivalent behavior:
      arr.filter(x => x >= low && x <= high)

    Examples:
      filter_outliers(np.array([1, 50, 3, 99, 7, 2, 100, 8]), 2, 50)
      → array([50, 3, 7, 2, 8])

    Hints: (arr >= low) & (arr <= high), boolean indexing
    """
    pass


# ============================================================================
# Exercise 4: Array Statistics
# ============================================================================

def array_stats(arr):
    """
    Given a 2D NumPy array, return a dict with:
      - "row_means": mean of each row (1D array)
      - "col_sums": sum of each column (1D array)
      - "overall_std": standard deviation of all elements (scalar)
      - "max_index": (row, col) tuple of the maximum element's location

    JS equivalent behavior:
      No clean JS equivalent — you'd need nested loops or a library.

    Example:
      arr = np.array([[1, 2, 3],
                      [4, 5, 6]])
      array_stats(arr)
      → {
          "row_means": array([2., 5.]),
          "col_sums": array([5, 7, 9]),
          "overall_std": ~1.707...,
          "max_index": (1, 2)
        }

    Hints: np.mean(axis=), np.sum(axis=), np.std(), np.argmax(), np.unravel_index()
    """
    pass


# ============================================================================
# Exercise 5: Broadcasting Challenge
# ============================================================================

def center_columns(arr):
    """
    Center each column of a 2D array by subtracting its column mean.
    After centering, each column should have a mean of ~0.

    This is a common preprocessing step in ML ("mean centering").

    JS equivalent behavior:
      No clean JS equivalent.

    Example:
      arr = np.array([[10, 200],
                      [20, 400],
                      [30, 600]])
      center_columns(arr)
      → array([[-10., -200.],
               [  0.,    0.],
               [ 10.,  200.]])

    Hints: np.mean(axis=0), broadcasting handles the subtraction
    """
    pass


# ============================================================================
# Exercise 6: DataFrame from Dict
# ============================================================================

def create_student_df():
    """
    Create and return a Pandas DataFrame with this data:

      name     | subject  | score | passed
      ---------|----------|-------|-------
      Ada      | math     | 92    | True
      Bob      | math     | 65    | False
      Charlie  | science  | 78    | True
      Diana    | science  | 45    | False
      Eve      | math     | 88    | True
      Frank    | science  | 95    | True

    JS equivalent behavior:
      const students = [
        {name: "Ada", subject: "math", score: 92, passed: true},
        ...
      ];

    Returns: a Pandas DataFrame with 6 rows and 4 columns

    Hints: pd.DataFrame({...})
    """
    pass


# ============================================================================
# Exercise 7: DataFrame Filtering
# ============================================================================

def filter_students(df):
    """
    Given the student DataFrame from Exercise 6, return a tuple of:
      1. DataFrame of only math students
      2. DataFrame of students who passed (passed == True)
      3. Series of names of students who scored above 80

    JS equivalent behavior:
      const math = students.filter(s => s.subject === 'math');
      const passed = students.filter(s => s.passed);
      const highScorers = students.filter(s => s.score > 80).map(s => s.name);

    Returns:
      (math_df, passed_df, high_scorer_names)

    Hints: df[df["col"] == value], .reset_index(drop=True) to clean up indices
    """
    pass


# ============================================================================
# Exercise 8: Data Cleaning
# ============================================================================

def clean_sales_data():
    """
    Create a messy DataFrame, then clean it. Return the CLEANED DataFrame.

    Start with this data (create it yourself):
      product  | price  | quantity | region
      ---------|--------|----------|--------
      Widget   | 10.0   | 5        | North
      Gadget   | NaN    | 3        | South
      Widget   | 10.0   | NaN      | East
      Doohick  | 25.0   | 2        | North
      Gadget   | 15.0   | 7        | NaN
      Widget   | 10.0   | 4        | West

    Cleaning steps:
      1. Fill missing prices with the median price
      2. Fill missing quantities with 0
      3. Fill missing regions with "Unknown"
      4. Add a "total" column = price * quantity
      5. Sort by total descending

    Returns: the cleaned, sorted DataFrame

    Hints: .fillna(), .median(), .sort_values()
    """
    pass


# ============================================================================
# Exercise 9: Groupby & Aggregation
# ============================================================================

def sales_summary(df):
    """
    Given the cleaned sales DataFrame from Exercise 8, return a summary
    DataFrame grouped by product with:
      - total_quantity: sum of quantity per product
      - avg_price: mean price per product
      - total_revenue: sum of total per product

    The result should be sorted by total_revenue descending.

    JS equivalent behavior:
      const grouped = _.groupBy(sales, 'product');
      Object.entries(grouped).map(([product, items]) => ({
        product,
        total_quantity: _.sumBy(items, 'quantity'),
        avg_price: _.meanBy(items, 'price'),
        total_revenue: _.sumBy(items, 'total'),
      })).sort((a, b) => b.total_revenue - a.total_revenue);

    Returns: a DataFrame with columns [total_quantity, avg_price, total_revenue]

    Hints: .groupby().agg(), named aggregation syntax, .sort_values()
    """
    pass


# ============================================================================
# Exercise 10: Visualization
# ============================================================================

def create_charts():
    """
    Create a figure with 2 subplots side by side (1 row, 2 columns):

    Left plot: A bar chart showing average score by subject from the
    student DataFrame (Exercise 6). Use any color you like.
    Title: "Average Score by Subject"

    Right plot: A histogram of all student scores with 5 bins.
    Title: "Score Distribution"

    Return the matplotlib figure object (don't call plt.show()).

    JS equivalent:
      No equivalent — you'd use D3.js or Chart.js.

    Returns: a matplotlib Figure object

    Hints:
      fig, axes = plt.subplots(1, 2, figsize=(12, 5))
      axes[0].bar(...), axes[1].hist(...)
      fig.tight_layout()
    """
    pass


# ============================================================================
# Test Runner
# ============================================================================

def run_tests():
    """Run all exercise checks and report pass/fail."""
    import matplotlib
    matplotlib.use("Agg")   # non-interactive backend for testing
    import matplotlib.pyplot as plt

    results = []
    total = 10

    def check(exercise_num, description, condition):
        status = "PASS" if condition else "FAIL"
        results.append((exercise_num, description, status))
        icon = "✅" if condition else "❌"
        print(f"  {icon} Exercise {exercise_num}: {description} — {status}")

    print("\n" + "=" * 60)
    print("  Module 02 Exercise Results")
    print("=" * 60 + "\n")

    # --- Exercise 1: Array Ops ---
    try:
        rev, reshaped, total_sum = array_ops()
        check(1, "Array ops (reverse, reshape, sum)",
              np.array_equal(rev, np.arange(20, 0, -1))
              and reshaped.shape == (4, 5)
              and total_sum == 210)
    except Exception as e:
        check(1, f"Array ops (Error: {e})", False)

    # --- Exercise 2: Normalize ---
    try:
        result = normalize_array(np.array([10, 20, 30, 40, 50]))
        check(2, "Normalize array to [0, 1]",
              np.allclose(result, [0.0, 0.25, 0.5, 0.75, 1.0]))
    except Exception as e:
        check(2, f"Normalize array (Error: {e})", False)

    # --- Exercise 3: Boolean Indexing ---
    try:
        result = filter_outliers(np.array([1, 50, 3, 99, 7, 2, 100, 8]), 2, 50)
        check(3, "Filter outliers with boolean indexing",
              np.array_equal(result, np.array([50, 3, 7, 2, 8])))
    except Exception as e:
        check(3, f"Filter outliers (Error: {e})", False)

    # --- Exercise 4: Array Stats ---
    try:
        test_arr = np.array([[1, 2, 3], [4, 5, 6]])
        stats = array_stats(test_arr)
        check(4, "Array statistics (means, sums, std, argmax)",
              np.allclose(stats["row_means"], [2.0, 5.0])
              and np.array_equal(stats["col_sums"], [5, 7, 9])
              and abs(stats["overall_std"] - np.std(test_arr)) < 0.001
              and stats["max_index"] == (1, 2))
    except Exception as e:
        check(4, f"Array statistics (Error: {e})", False)

    # --- Exercise 5: Center Columns ---
    try:
        test_arr = np.array([[10.0, 200.0], [20.0, 400.0], [30.0, 600.0]])
        centered = center_columns(test_arr)
        check(5, "Center columns (mean ≈ 0)",
              np.allclose(centered.mean(axis=0), [0.0, 0.0])
              and centered.shape == (3, 2))
    except Exception as e:
        check(5, f"Center columns (Error: {e})", False)

    # --- Exercise 6: Create DataFrame ---
    try:
        sdf = create_student_df()
        check(6, "Create student DataFrame",
              isinstance(sdf, pd.DataFrame)
              and sdf.shape == (6, 4)
              and list(sdf.columns) == ["name", "subject", "score", "passed"]
              and sdf["name"].iloc[0] == "Ada")
    except Exception as e:
        check(6, f"Create student DataFrame (Error: {e})", False)

    # --- Exercise 7: Filter DataFrame ---
    try:
        sdf = create_student_df()
        math_df, passed_df, high_names = filter_students(sdf)
        check(7, "Filter students (math, passed, high scorers)",
              len(math_df) == 3
              and len(passed_df) == 4
              and set(high_names) == {"Ada", "Eve", "Frank"})
    except Exception as e:
        check(7, f"Filter students (Error: {e})", False)

    # --- Exercise 8: Clean Data ---
    try:
        cleaned = clean_sales_data()
        check(8, "Clean sales data (fill NaN, add total, sort)",
              cleaned.isnull().sum().sum() == 0
              and "total" in cleaned.columns
              and cleaned["total"].is_monotonic_decreasing)
    except Exception as e:
        check(8, f"Clean sales data (Error: {e})", False)

    # --- Exercise 9: Groupby ---
    try:
        cleaned = clean_sales_data()
        summary = sales_summary(cleaned)
        check(9, "Sales summary (groupby + agg)",
              isinstance(summary, pd.DataFrame)
              and "total_revenue" in summary.columns
              and "avg_price" in summary.columns
              and "total_quantity" in summary.columns
              and summary["total_revenue"].is_monotonic_decreasing)
    except Exception as e:
        check(9, f"Sales summary (Error: {e})", False)

    # --- Exercise 10: Visualization ---
    try:
        fig = create_charts()
        axes = fig.get_axes()
        check(10, "Create 2 subplot charts",
              fig is not None
              and len(axes) == 2
              and axes[0].get_title() == "Average Score by Subject"
              and axes[1].get_title() == "Score Distribution")
        plt.close(fig)
    except Exception as e:
        check(10, f"Create charts (Error: {e})", False)

    # --- Summary ---
    passed = sum(1 for _, _, s in results if s == "PASS")
    print(f"\n{'=' * 60}")
    print(f"  Score: {passed}/{total} exercises passed")
    if passed == total:
        print("  🎉 Perfect score! You've mastered Module 02!")
    elif passed >= 7:
        print("  👏 Great work! Review the ones you missed.")
    elif passed >= 4:
        print("  💪 Good start! Keep practicing.")
    else:
        print("  📚 Review the notebooks and try again. You've got this!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_tests()
