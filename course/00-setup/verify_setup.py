"""
Module 00: Environment Verification Script
Run this to confirm all course dependencies are properly installed.

Usage:
    python 00-setup/verify_setup.py
"""

import sys
import importlib
import shutil


def check_python_version():
    """We need Python 3.10+ for modern syntax features used in this course."""
    major, minor = sys.version_info[:2]
    if major >= 3 and minor >= 10:
        return True, f"Python {major}.{minor}.{sys.version_info[2]}"
    return False, f"Python {major}.{minor} (need 3.10+)"


def check_package(package_name, import_name=None):
    """Try importing a package and report success/failure."""
    import_name = import_name or package_name
    try:
        mod = importlib.import_module(import_name)
        version = getattr(mod, "__version__", "installed")
        return True, version
    except ImportError:
        return False, "NOT FOUND"


def check_ollama():
    """Check if Ollama CLI is available (optional for Module 05+)."""
    return shutil.which("ollama") is not None


def main():
    print("=" * 60)
    print("  AI Engineering Course - Environment Check")
    print("=" * 60)
    print()

    all_ok = True

    # Python version
    ok, info = check_python_version()
    status = "OK" if ok else "FAIL"
    print(f"  [{status}] Python version: {info}")
    if not ok:
        all_ok = False

    # Core packages grouped by module
    groups = {
        "Core / Jupyter": [
            ("jupyter", "jupyter"),
            ("ipykernel", "ipykernel"),
        ],
        "Module 02 - Data Essentials": [
            ("numpy", "numpy"),
            ("pandas", "pandas"),
            ("matplotlib", "matplotlib"),
            ("seaborn", "seaborn"),
        ],
        "Module 03 - ML Intuition": [
            ("scikit-learn", "sklearn"),
        ],
        "Module 03b - fast.ai Lite": [
            ("fastai", "fastai"),
        ],
        "Module 04 - NLP Basics": [
            ("nltk", "nltk"),
            ("transformers", "transformers"),
            ("torch", "torch"),
        ],
        "Module 06 - LLM APIs": [
            ("openai", "openai"),
            ("anthropic", "anthropic"),
            ("python-dotenv", "dotenv"),
        ],
        "Module 07 - Embeddings & Vectors": [
            ("sentence-transformers", "sentence_transformers"),
            ("chromadb", "chromadb"),
        ],
        "Module 08-09 - RAG & Agents": [
            ("langchain", "langchain"),
            ("langgraph", "langgraph"),
        ],
        "Module 10 - Production": [
            ("fastapi", "fastapi"),
            ("uvicorn", "uvicorn"),
            ("pydantic", "pydantic"),
            ("httpx", "httpx"),
        ],
    }

    for group_name, packages in groups.items():
        print(f"\n  --- {group_name} ---")
        for display_name, import_name in packages:
            ok, info = check_package(display_name, import_name)
            status = "OK" if ok else "MISSING"
            print(f"  [{status:>7}] {display_name}: {info}")
            if not ok:
                all_ok = False

    # Ollama (optional)
    print(f"\n  --- Optional Tools ---")
    ollama_ok = check_ollama()
    status = "OK" if ollama_ok else "MISSING"
    print(f"  [{status:>7}] ollama CLI: {'found' if ollama_ok else 'not found (install from https://ollama.ai)'}")

    # .env file check
    from pathlib import Path
    env_path = Path(__file__).parent.parent / ".env"
    env_ok = env_path.exists()
    status = "OK" if env_ok else "SKIPPED"
    print(f"  [{status:>7}] .env file: {'found' if env_ok else 'not found (needed for Modules 06+)'}")

    # Summary
    print()
    print("=" * 60)
    if all_ok:
        print("  All checks passed! You're ready to start the course.")
    else:
        print("  Some packages are missing. Run:")
        print("    pip install -r requirements.txt")
        print("  Then re-run this script.")
    print("=" * 60)


if __name__ == "__main__":
    main()
