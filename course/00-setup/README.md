# Module 00: Environment Setup

Get your machine ready for the entire course. This takes about 30-60 minutes.

## Step 1: Verify Python

You should already have Python via the project's Makefile. Confirm:

```bash
python3 --version   # Should be 3.10 or higher
```

If not installed, run from the project root:

```bash
make install-python
```

## Step 2: Create a Virtual Environment

A virtual environment keeps this course's packages isolated (like a project-level `node_modules`).

```bash
cd /Users/ahsan/Projects/sys-setup/course

# Create the virtual environment
python3 -m venv .venv

# Activate it (you'll do this every time you open a new terminal)
source .venv/bin/activate

# Your prompt should now show (.venv) at the beginning
```

**JS analogy**: This is like having a local `node_modules` -- packages install here, not globally.

## Step 3: Install Course Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs everything for all 11 modules. It may take several minutes (large packages like PyTorch are included).

## Step 4: Verify Jupyter Works

```bash
# Register the virtual environment as a Jupyter kernel
python -m ipykernel install --user --name=ai-course --display-name="AI Course (Python)"

# Launch Jupyter
jupyter notebook
```

This opens a browser tab. You should see the course folders. Try creating a new notebook and running `print("Hello AI!")`.

## Step 5: Configure Cursor / VS Code

Install these extensions (if not already installed):

1. **Python** (by Microsoft) -- Python language support
2. **Jupyter** (by Microsoft) -- Run notebooks inside the editor
3. **Pylance** (by Microsoft) -- Better Python IntelliSense

After installing, open any `.ipynb` file in Cursor. When prompted for a kernel, select **"AI Course (Python)"**.

## Step 6: Install Ollama (for Local LLMs Later)

You'll need this in Module 05. Install it now so it's ready:

1. Visit [https://ollama.ai](https://ollama.ai) and download for macOS
2. Install and run it
3. Pull a small model to test:

```bash
ollama pull llama3.2:1b
ollama run llama3.2:1b "Say hello in one sentence"
```

## Step 7: Set Up API Keys (for Modules 06+)

You'll need API keys for OpenAI and/or Anthropic later. You can set these up now or when you reach Module 06.

Create a `.env` file in the course root:

```bash
# course/.env
OPENAI_API_KEY=sk-your-key-here
ANTHROPIC_API_KEY=sk-ant-your-key-here
```

Get your keys:
- OpenAI: [https://platform.openai.com/api-keys](https://platform.openai.com/api-keys)
- Anthropic: [https://console.anthropic.com/settings/keys](https://console.anthropic.com/settings/keys)

**Important**: Add `.env` to your `.gitignore` so you never commit secrets.

## Step 8: Verify Everything

Run the verification script:

```bash
python 00-setup/verify_setup.py
```

This checks that all critical packages are importable and reports any issues.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `python3: command not found` | Run `make install-python` from project root |
| `pip install` fails on torch | Try: `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| Jupyter kernel not found | Re-run: `python -m ipykernel install --user --name=ai-course` |
| Ollama not responding | Make sure the Ollama app is running (check menu bar) |

## Next Step

Once everything passes, move on to [Module 01: Python for JS Developers](../01-python-for-js-devs/).
