# -----------------------------
# Configuration
# -----------------------------

PYTHON := uv run python
RUFF := uv run ruff
MYPY := uv run mypy
PYTEST := uv run pytest
PRECOMMIT := uv run pre-commit

# Default target
.DEFAULT_GOAL := help

# -----------------------------
# Help
# -----------------------------

help:
	@echo ""
	@echo "Available targets:"
	@echo "  make format     - Format code with Ruff"
	@echo "  make lint       - Lint code with Ruff (auto-fix)"
	@echo "  make lint-check - Lint code with Ruff (no fixes)"
	@echo "  make type       - Run mypy"
	@echo "  make test       - Run pytest"
	@echo "  make check      - Run format, lint, type, test"
	@echo "  make hooks      - Install pre-commit hooks"
	@echo "  make hooks-run  - Run pre-commit on all files"
	@echo "  make einstall   - python editable install"
	@echo "  make dev        - python dev group dependencies"
	@echo ""

# -----------------------------
# Code quality
# -----------------------------

format:
	$(RUFF) format .

lint:
	$(RUFF) check --fix .

lint-check:
	$(RUFF) check .

type:
	$(MYPY) .

test:
	$(PYTEST)

check: format lint type test

# -----------------------------
# Pre-commit
# -----------------------------

hooks:
	$(PRECOMMIT) install

hooks-run:
	$(PRECOMMIT) run --all-files


# ----------------------------
# install stuff
# ----------------------------

einstall:
	uv pip install -e ".[all]"

dev:
	uv sync --dev
