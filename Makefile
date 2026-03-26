# =============================================================================
# Web Developer Sys-Setup Makefile
# Python | FastAPI | Flask | Node.js | Yarn | PostgreSQL | Next.js | React
# Run: make setup-all (single command for full setup)
# =============================================================================

# Ensure Homebrew paths (Apple Silicon + Intel) for same-session use
export PATH := /opt/homebrew/bin:/usr/local/bin:$(PATH)

.PHONY: setup-all check-prereqs install-homebrew install-node install-yarn \
        install-postgres install-postgres-user install-python install-python-packages \
        verify check-macos

# Default target - run full setup
setup-all: check-prereqs install-homebrew install-node install-yarn \
           install-postgres install-postgres-user install-python install-python-packages verify
	@echo ""
	@echo "✅ Setup complete! All packages installed successfully."
	@echo ""

# -----------------------------------------------------------------------------
# 1. Prerequisites & Environment Checks
# -----------------------------------------------------------------------------
check-prereqs: check-macos check-make
	@echo "✓ Prerequisites OK"

check-macos:
	@if [ "$$(uname)" != "Darwin" ]; then \
		echo "❌ ERROR: This Makefile targets macOS. Uname=$$(uname)"; \
		exit 1; \
	fi
	@echo "✓ macOS detected"

check-make:
	@if [ -z "$$(command -v make 2>/dev/null)" ]; then \
		echo "❌ ERROR: 'make' not found. Install Xcode Command Line Tools: xcode-select --install"; \
		exit 1; \
	fi

# -----------------------------------------------------------------------------
# 2. Homebrew (macOS package manager)
# -----------------------------------------------------------------------------
install-homebrew:
	@echo ""
	@echo "--- Installing Homebrew ---"
	@if command -v brew >/dev/null 2>&1; then \
		echo "✓ Homebrew already installed"; \
		brew update 2>/dev/null || true; \
	else \
		echo "Installing Homebrew..."; \
		NONINTERACTIVE=1 /bin/bash -c "$$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" || { \
			echo "❌ ERROR: Homebrew installation failed"; \
			exit 1; \
		}; \
		echo "✓ Homebrew installed"; \
	fi

# -----------------------------------------------------------------------------
# 3. Node.js (via Homebrew or nvm)
# -----------------------------------------------------------------------------
install-node:
	@echo ""
	@echo "--- Installing Node.js ---"
	@if command -v node >/dev/null 2>&1; then \
		echo "✓ Node.js already installed: $$(node -v)"; \
	elif command -v brew >/dev/null 2>&1; then \
		brew install node 2>/dev/null || { echo "❌ Node.js install failed"; exit 1; }; \
		echo "✓ Node.js installed: $$(node -v)"; \
	else \
		echo "❌ ERROR: Install Homebrew first (run: make install-homebrew)"; \
		exit 1; \
	fi

# -----------------------------------------------------------------------------
# 4. Yarn
# -----------------------------------------------------------------------------
install-yarn:
	@echo ""
	@echo "--- Installing Yarn ---"
	@if command -v yarn >/dev/null 2>&1; then \
		echo "✓ Yarn already installed: $$(yarn -v 2>/dev/null)"; \
	elif command -v npm >/dev/null 2>&1; then \
		npm install -g yarn 2>/dev/null || { echo "❌ Yarn install failed"; exit 1; }; \
		echo "✓ Yarn installed"; \
	else \
		echo "❌ ERROR: Install Node.js first (run: make install-node)"; \
		exit 1; \
	fi

# -----------------------------------------------------------------------------
# 5. PostgreSQL
# -----------------------------------------------------------------------------
install-postgres:
	@echo ""
	@echo "--- Installing PostgreSQL ---"
	@if command -v brew >/dev/null 2>&1; then \
		if brew list postgresql@16 >/dev/null 2>&1 || brew list postgresql@14 >/dev/null 2>&1 || brew list postgresql >/dev/null 2>&1; then \
			echo "✓ PostgreSQL already installed"; \
		else \
			brew install postgresql@16 2>/dev/null || brew install postgresql 2>/dev/null || { \
				echo "❌ PostgreSQL install failed"; \
				exit 1; \
			}; \
			echo "✓ PostgreSQL installed"; \
		fi; \
	else \
		echo "⚠ WARN: Homebrew not found. Skipping PostgreSQL."; \
	fi

# -----------------------------------------------------------------------------
# 5b. PostgreSQL user (postgres/postgres)
# -----------------------------------------------------------------------------
install-postgres-user:
	@echo ""
	@echo "--- Setting up PostgreSQL user (postgres/postgres) ---"
	@if ! command -v psql >/dev/null 2>&1; then \
		echo "⚠ psql not found. Skipping postgres user setup (run make install-postgres first)"; \
		exit 0; \
	fi; \
	PG_SVC=$$(brew services list 2>/dev/null | grep -E 'postgresql(@[0-9]+)?' | awk '$$2=="started" || $$2=="none" {print $$1; exit}'); \
	if [ -z "$$PG_SVC" ]; then \
		PG_SVC="postgresql@16"; brew services start postgresql@16 2>/dev/null || PG_SVC="postgresql"; brew services start postgresql 2>/dev/null || true; \
	else \
		brew services start $$PG_SVC 2>/dev/null || true; \
	fi; \
	echo "Waiting for PostgreSQL to be ready..."; \
	for i in 1 2 3 4 5 6 7 8 9 10; do \
		if psql -d postgres -c '\q' 2>/dev/null; then break; fi; \
		sleep 1; \
		if [ $$i -eq 10 ]; then echo "❌ PostgreSQL not ready. Start manually: brew services start postgresql@16"; exit 1; fi; \
	done; \
	PG_SQL=$$(mktemp); \
	printf '%s\n' "DO \\$$\\$$" "BEGIN" "  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'postgres') THEN" "    CREATE ROLE postgres WITH LOGIN SUPERUSER PASSWORD 'postgres';" "  ELSE" "    ALTER ROLE postgres WITH PASSWORD 'postgres';" "  END IF;" "END" "\\$$\\$$;" > "$$PG_SQL"; \
	psql -d postgres -f "$$PG_SQL" 2>/dev/null || { rm -f "$$PG_SQL"; echo "❌ Failed to create/update postgres user"; exit 1; }; \
	rm -f "$$PG_SQL"; \
	echo "✓ PostgreSQL user 'postgres' ready (password: postgres)"

# -----------------------------------------------------------------------------
# 6. Python (via Homebrew or pyenv)
# -----------------------------------------------------------------------------
install-python:
	@echo ""
	@echo "--- Installing Python ---"
	@if command -v python3 >/dev/null 2>&1; then \
		PY_VER=$$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null); \
		echo "✓ Python already installed: $$PY_VER"; \
	elif command -v brew >/dev/null 2>&1; then \
		brew install python@3.12 2>/dev/null || brew install python 2>/dev/null || { \
			echo "❌ Python install failed"; \
			exit 1; \
		}; \
		echo "✓ Python installed"; \
	else \
		echo "❌ ERROR: Install Homebrew first"; \
		exit 1; \
	fi

# -----------------------------------------------------------------------------
# 7. Python packages (FastAPI, Flask, etc.)
# -----------------------------------------------------------------------------
install-python-packages:
	@echo ""
	@echo "--- Installing Python packages ---"
	@PY=$$(command -v python3 2>/dev/null || command -v python 2>/dev/null); \
	if [ -z "$$PY" ]; then \
		echo "❌ ERROR: Python not found. Run: make install-python"; \
		exit 1; \
	fi; \
	echo "Using: $$PY"; \
	$$PY -m pip install --upgrade pip 2>/dev/null || true; \
	if [ -f requirements.txt ]; then \
		$$PY -m pip install -r requirements.txt 2>/dev/null || { \
			echo "❌ pip install -r requirements.txt failed"; exit 1; \
		}; \
	else \
		$$PY -m pip install fastapi uvicorn flask psycopg2-binary sqlalchemy python-dotenv httpx pytest pytest-asyncio 2>/dev/null || { \
			echo "❌ Python package install failed"; exit 1; \
		}; \
	fi; \
	echo "✓ Python packages installed (FastAPI, Flask, psycopg2-binary, etc.)"

# -----------------------------------------------------------------------------
# 8. Verification
# -----------------------------------------------------------------------------
verify:
	@echo ""
	@echo "--- Verifying installation ---"
	@ERR=0; \
	[ -n "$$(command -v node 2>/dev/null)" ]  || { echo "❌ node not found"; ERR=1; }; \
	[ -n "$$(command -v npm 2>/dev/null)" ]   || { echo "❌ npm not found";  ERR=1; }; \
	[ -n "$$(command -v yarn 2>/dev/null)" ]  || { echo "❌ yarn not found"; ERR=1; }; \
	[ -n "$$(command -v python3 2>/dev/null)" ] || [ -n "$$(command -v python 2>/dev/null)" ] || { echo "❌ python not found"; ERR=1; }; \
	[ -n "$$(command -v psql 2>/dev/null)" ]  || echo "⚠ psql not in PATH (PostgreSQL may need: brew services start postgresql@16)"; \
	if [ $$ERR -eq 1 ]; then echo ""; echo "❌ Verification failed"; exit 1; fi; \
	echo "✓ All core tools verified"

# -----------------------------------------------------------------------------
# Optional: Create Next.js + React starter
# -----------------------------------------------------------------------------
init-nextjs:
	@echo ""
	@echo "--- Creating Next.js + React app ---"
	@if ! command -v npx >/dev/null 2>&1; then \
		echo "❌ Node.js/npx required. Run: make install-node"; exit 1; \
	fi; \
	if [ -d "app" ]; then echo "⚠ 'app' dir exists, skipping"; exit 0; fi; \
	npx create-next-app@latest app --typescript --tailwind --eslint --app --src-dir --no-turbopack --import-alias "@/*" 2>/dev/null || { \
		echo "❌ create-next-app failed"; exit 1; \
	}; \
	echo "✓ Next.js app created in ./app"

# -----------------------------------------------------------------------------
# Help
# -----------------------------------------------------------------------------
help:
	@echo "Usage:"
	@echo "  make setup-all       - Full setup (recommended)"
	@echo "  make install-homebrew"
	@echo "  make install-node"
	@echo "  make install-yarn"
	@echo "  make install-postgres"
	@echo "  make install-postgres-user  - Create postgres user (postgres/postgres)"
	@echo "  make install-python"
	@echo "  make install-python-packages"
	@echo "  make verify          - Check installations"
	@echo "  make init-nextjs     - Create Next.js + React app in ./app"
