.PHONY: help install lint format typecheck test test-fast cov docs docs-serve build assets clean

PY ?= python

help:  ## Show this help
	@grep -E "^[a-z-]+:.*##" $(MAKEFILE_LIST) | awk -F ":.*## " '{printf "  \033[36m%-11s\033[0m %s\n", $$1, $$2}'

install:  ## Install for development (editable, all extras)
	$(PY) -m pip install -e ".[dev,docs,all]"

lint:  ## Lint and check formatting
	ruff check .
	ruff format --check src tests

format:  ## Auto-format and fix lint
	ruff format src tests
	ruff check --fix .

typecheck:  ## Type-check with mypy
	mypy

test:  ## Run the full test suite
	$(PY) -m pytest -q

test-fast:  ## Skip slow, perf and torch tests
	$(PY) -m pytest -q -m "not slow and not perf and not torch"

cov:  ## Coverage (use coverage run, not pytest --cov: see CONTRIBUTING)
	$(PY) -m coverage run -m pytest -q
	$(PY) -m coverage report --fail-under=90

docs:  ## Build the documentation site (strict)
	NO_MKDOCS_2_WARNING=1 mkdocs build --strict

docs-serve:  ## Serve the docs locally with live reload
	NO_MKDOCS_2_WARNING=1 mkdocs serve

build:  ## Build sdist and wheel, then check them
	$(PY) -m build
	$(PY) -m twine check --strict dist/*

assets:  ## Regenerate the logo and the terminal screenshots from real output
	$(PY) docs/assets/src/make_logo.py
	$(PY) docs/assets/src/make_screenshots.py

clean:  ## Remove build and cache files
	rm -rf build dist site .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
