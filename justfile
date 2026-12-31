set shell := ["bash", "-euo", "pipefail", "-c"]

default: check

sync:
    uv sync

lint:
    uv run ruff check src tests
    uv run ruff format --check src tests

fmt:
    uv run ruff format src tests
    uv run ruff check --fix src tests

typecheck:
    uv run mypy src

test:
    uv run pytest -q

check: lint typecheck test
