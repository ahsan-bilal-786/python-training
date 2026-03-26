"""
Module 01 Exercises: Python for JavaScript Developers
=====================================================

10 exercises covering everything from Module 01:
  - String manipulation
  - List operations
  - Dict manipulation
  - Classes and OOP
  - List comprehensions
  - Generators
  - Decorators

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
  - Don't import anything extra unless the exercise says to
  - Use Python idioms, not translated JavaScript
  - If stuck, revisit the relevant notebook section
"""


# ============================================================================
# Exercise 1: String Reversal & Palindrome Check
# ============================================================================

def is_palindrome(text):
    """
    Return True if `text` is a palindrome (reads the same forwards and backwards).
    Ignore case and non-alphanumeric characters.

    JS equivalent behavior:
      function isPalindrome(text) {
        const cleaned = text.toLowerCase().replace(/[^a-z0-9]/g, '');
        return cleaned === cleaned.split('').reverse().join('');
      }

    Examples:
      is_palindrome("racecar")           → True
      is_palindrome("A man, a plan, a canal: Panama") → True
      is_palindrome("hello")             → False

    Hints: str.isalnum(), slicing with [::-1]
    """
    pass


# ============================================================================
# Exercise 2: FizzBuzz as a List
# ============================================================================

def fizzbuzz(n):
    """
    Return a list of strings from 1 to n (inclusive) where:
      - Multiples of 3 → "Fizz"
      - Multiples of 5 → "Buzz"
      - Multiples of both → "FizzBuzz"
      - Otherwise → the number as a string

    JS equivalent behavior:
      function fizzbuzz(n) {
        return Array.from({length: n}, (_, i) => {
          const num = i + 1;
          if (num % 15 === 0) return "FizzBuzz";
          if (num % 3 === 0) return "Fizz";
          if (num % 5 === 0) return "Buzz";
          return String(num);
        });
      }

    Example:
      fizzbuzz(15)[-3:] → ["13", "14", "FizzBuzz"]

    Challenge: try using a list comprehension!
    """
    pass


# ============================================================================
# Exercise 3: Word Frequency Counter
# ============================================================================

def word_frequencies(text):
    """
    Return a dict mapping each lowercase word to its frequency count.
    Strip punctuation from word boundaries (periods, commas, etc.).

    JS equivalent behavior:
      function wordFrequencies(text) {
        return text.toLowerCase().replace(/[^a-z0-9\s]/g, '').split(/\s+/)
          .filter(w => w.length > 0)
          .reduce((acc, w) => ({ ...acc, [w]: (acc[w] || 0) + 1 }), {});
      }

    Example:
      word_frequencies("the cat sat on the mat, the cat slept")
      → {"the": 3, "cat": 2, "sat": 1, "on": 1, "mat": 1, "slept": 1}

    Hints: str.lower(), str.split(), str.strip(".,!?;:\"'")
    """
    pass


# ============================================================================
# Exercise 4: Flatten Nested Lists
# ============================================================================

def flatten(nested):
    """
    Take a list that may contain nested lists (any depth) and return a flat list.

    JS equivalent behavior:
      function flatten(arr) { return arr.flat(Infinity); }

    Examples:
      flatten([1, [2, 3], [4, [5, 6]]])  → [1, 2, 3, 4, 5, 6]
      flatten([[1, 2], [3], [4, [5]]])    → [1, 2, 3, 4, 5]
      flatten([1, 2, 3])                  → [1, 2, 3]

    Hints: isinstance(item, list), recursion
    """
    pass


# ============================================================================
# Exercise 5: Dict Manipulation — Invert & Merge
# ============================================================================

def invert_dict(d):
    """
    Swap keys and values in a dict. If multiple keys have the same value,
    the last one wins.

    JS equivalent behavior:
      function invertDict(obj) {
        return Object.fromEntries(Object.entries(obj).map(([k, v]) => [v, k]));
      }

    Example:
      invert_dict({"a": 1, "b": 2, "c": 3}) → {1: "a", 2: "b", 3: "c"}

    Challenge: use a dict comprehension!
    """
    pass


def merge_dicts(*dicts):
    """
    Merge any number of dicts into one. Later dicts override earlier ones.

    JS equivalent behavior:
      function mergeDicts(...objects) { return Object.assign({}, ...objects); }

    Example:
      merge_dicts({"a": 1}, {"b": 2}, {"a": 3, "c": 4})
      → {"a": 3, "b": 2, "c": 4}

    Hints: dict unpacking with ** or a loop
    """
    pass


# ============================================================================
# Exercise 6: Matrix Operations with Comprehensions
# ============================================================================

def transpose(matrix):
    """
    Transpose a 2D matrix (swap rows and columns) using a list comprehension.

    JS equivalent behavior:
      function transpose(matrix) {
        return matrix[0].map((_, i) => matrix.map(row => row[i]));
      }

    Example:
      transpose([[1, 2, 3], [4, 5, 6]]) → [[1, 4], [2, 5], [3, 6]]

    Requirement: must use a list comprehension (not zip)
    """
    pass


# ============================================================================
# Exercise 7: BankAccount Class
# ============================================================================

class BankAccount:
    """
    A simple bank account with deposit, withdraw, and transfer.

    JS equivalent behavior:
      class BankAccount {
        constructor(owner, balance = 0) {
          this.owner = owner;
          this._balance = balance;
          this._history = [];
        }
        get balance() { return this._balance; }
        deposit(amount) { ... }
        withdraw(amount) { ... }
        transfer(other, amount) { ... }
      }

    Requirements:
      - __init__(self, owner, balance=0): set owner, _balance, _history (empty list)
      - balance property (read-only via @property)
      - deposit(amount): add to balance, record in history as ("deposit", amount)
                         raise ValueError if amount <= 0
      - withdraw(amount): subtract from balance, record as ("withdraw", amount)
                          raise ValueError if amount <= 0 or amount > balance
      - transfer(other, amount): withdraw from self, deposit to other
                                 record as ("transfer_out", amount) on self
                                 record as ("transfer_in", amount) on other
      - __str__: return "BankAccount(owner={owner}, balance={balance})"
    """

    def __init__(self, owner, balance=0):
        pass

    @property
    def balance(self):
        pass

    def deposit(self, amount):
        pass

    def withdraw(self, amount):
        pass

    def transfer(self, other, amount):
        pass

    def __str__(self):
        pass


# ============================================================================
# Exercise 8: Comprehension Gymnastics
# ============================================================================

def extract_emails(data):
    """
    Given a list of user dicts, extract emails of active users who have verified
    their email. Return a sorted list of emails.

    JS equivalent behavior:
      function extractEmails(data) {
        return data
          .filter(u => u.active && u.verified)
          .map(u => u.email)
          .sort();
      }

    Example:
      data = [
          {"name": "Ada", "email": "ada@dev.io", "active": True, "verified": True},
          {"name": "Bob", "email": "bob@dev.io", "active": False, "verified": True},
          {"name": "Cat", "email": "cat@dev.io", "active": True, "verified": False},
          {"name": "Dan", "email": "dan@dev.io", "active": True, "verified": True},
      ]
      extract_emails(data) → ["ada@dev.io", "dan@dev.io"]

    Challenge: solve it in one line using a sorted comprehension!
    """
    pass


# ============================================================================
# Exercise 9: Build a Generator — Fibonacci
# ============================================================================

def fibonacci_gen(limit):
    """
    A generator that yields Fibonacci numbers up to (but not exceeding) `limit`.

    JS equivalent behavior:
      function* fibonacciGen(limit) {
        let [a, b] = [0, 1];
        while (a <= limit) { yield a; [a, b] = [b, a + b]; }
      }

    Example:
      list(fibonacci_gen(21)) → [0, 1, 1, 2, 3, 5, 8, 13, 21]
      list(fibonacci_gen(10)) → [0, 1, 1, 2, 3, 5, 8]

    Hints: yield, while loop, tuple swap (a, b = b, a + b)
    """
    pass


# ============================================================================
# Exercise 10: Build a Decorator — @validate_args
# ============================================================================

def validate_args(*types):
    """
    A decorator factory that validates function arguments match the given types.
    Raise TypeError if any argument doesn't match.

    JS has no built-in equivalent — you'd use TypeScript or runtime checks.

    Usage:
      @validate_args(str, int)
      def repeat(text, times):
          return text * times

      repeat("ha", 3)    → "hahaha" (works fine)
      repeat("ha", "3")  → TypeError: Argument 2 must be int, got str

    Requirements:
      - Accept any number of types as arguments to the factory
      - Check each positional argument against the corresponding type
      - If a mismatch is found, raise TypeError with a helpful message
      - Use functools.wraps to preserve the wrapped function's metadata

    Hints: zip(args, types), isinstance(), enumerate for the index
    """
    import functools

    pass


# ============================================================================
# Test Runner
# ============================================================================

def run_tests():
    """Run all exercise checks and report pass/fail."""
    results = []
    total = 10

    def check(exercise_num, description, condition):
        status = "PASS" if condition else "FAIL"
        results.append((exercise_num, description, status))
        icon = "✅" if condition else "❌"
        print(f"  {icon} Exercise {exercise_num}: {description} — {status}")

    print("\n" + "=" * 60)
    print("  Module 01 Exercise Results")
    print("=" * 60 + "\n")

    # --- Exercise 1: Palindrome ---
    try:
        check(1, "Palindrome detection",
              is_palindrome("racecar") is True
              and is_palindrome("A man, a plan, a canal: Panama") is True
              and is_palindrome("hello") is False
              and is_palindrome("Was it a car or a cat I saw?") is True)
    except Exception as e:
        check(1, f"Palindrome detection (Error: {e})", False)

    # --- Exercise 2: FizzBuzz ---
    try:
        fb = fizzbuzz(15)
        check(2, "FizzBuzz list",
              fb[0] == "1"
              and fb[2] == "Fizz"
              and fb[4] == "Buzz"
              and fb[14] == "FizzBuzz"
              and len(fb) == 15)
    except Exception as e:
        check(2, f"FizzBuzz list (Error: {e})", False)

    # --- Exercise 3: Word Frequencies ---
    try:
        freq = word_frequencies("the cat sat on the mat, the cat slept")
        check(3, "Word frequency counter",
              freq.get("the") == 3
              and freq.get("cat") == 2
              and freq.get("mat") == 1
              and "mat," not in freq)
    except Exception as e:
        check(3, f"Word frequency counter (Error: {e})", False)

    # --- Exercise 4: Flatten ---
    try:
        check(4, "Flatten nested lists",
              flatten([1, [2, 3], [4, [5, 6]]]) == [1, 2, 3, 4, 5, 6]
              and flatten([[1], [2, [3, [4]]]]) == [1, 2, 3, 4]
              and flatten([1, 2, 3]) == [1, 2, 3])
    except Exception as e:
        check(4, f"Flatten nested lists (Error: {e})", False)

    # --- Exercise 5: Dict Manipulation ---
    try:
        check(5, "Invert & merge dicts",
              invert_dict({"a": 1, "b": 2}) == {1: "a", 2: "b"}
              and merge_dicts({"a": 1}, {"b": 2}, {"a": 3}) == {"a": 3, "b": 2})
    except Exception as e:
        check(5, f"Invert & merge dicts (Error: {e})", False)

    # --- Exercise 6: Transpose ---
    try:
        check(6, "Matrix transpose",
              transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]
              and transpose([[1], [2], [3]]) == [[1, 2, 3]])
    except Exception as e:
        check(6, f"Matrix transpose (Error: {e})", False)

    # --- Exercise 7: BankAccount ---
    try:
        acc1 = BankAccount("Ada", 100)
        acc2 = BankAccount("Grace", 50)
        acc1.deposit(50)
        acc1.withdraw(30)
        acc1.transfer(acc2, 40)

        overdraw_caught = False
        try:
            acc1.withdraw(9999)
        except ValueError:
            overdraw_caught = True

        check(7, "BankAccount class",
              acc1.balance == 80
              and acc2.balance == 90
              and overdraw_caught
              and str(acc1) == "BankAccount(owner=Ada, balance=80)")
    except Exception as e:
        check(7, f"BankAccount class (Error: {e})", False)

    # --- Exercise 8: Extract Emails ---
    try:
        users = [
            {"name": "Ada", "email": "ada@dev.io", "active": True, "verified": True},
            {"name": "Bob", "email": "bob@dev.io", "active": False, "verified": True},
            {"name": "Cat", "email": "cat@dev.io", "active": True, "verified": False},
            {"name": "Dan", "email": "dan@dev.io", "active": True, "verified": True},
        ]
        check(8, "Extract active verified emails",
              extract_emails(users) == ["ada@dev.io", "dan@dev.io"])
    except Exception as e:
        check(8, f"Extract active verified emails (Error: {e})", False)

    # --- Exercise 9: Fibonacci Generator ---
    try:
        fib_list = list(fibonacci_gen(21))
        check(9, "Fibonacci generator",
              fib_list == [0, 1, 1, 2, 3, 5, 8, 13, 21]
              and list(fibonacci_gen(10)) == [0, 1, 1, 2, 3, 5, 8])
    except Exception as e:
        check(9, f"Fibonacci generator (Error: {e})", False)

    # --- Exercise 10: Validate Args Decorator ---
    try:
        @validate_args(str, int)
        def repeat(text, times):
            return text * times

        type_error_caught = False
        try:
            repeat("ha", "3")
        except TypeError:
            type_error_caught = True

        check(10, "Validate args decorator",
              repeat("ha", 3) == "hahaha"
              and type_error_caught)
    except Exception as e:
        check(10, f"Validate args decorator (Error: {e})", False)

    # --- Summary ---
    passed = sum(1 for _, _, s in results if s == "PASS")
    print(f"\n{'=' * 60}")
    print(f"  Score: {passed}/{total} exercises passed")
    if passed == total:
        print("  🎉 Perfect score! You've mastered Module 01!")
    elif passed >= 7:
        print("  👏 Great work! Review the ones you missed.")
    elif passed >= 4:
        print("  💪 Good start! Keep practicing.")
    else:
        print("  📚 Review the notebooks and try again. You've got this!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_tests()
