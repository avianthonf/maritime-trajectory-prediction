.PHONY: lint format test quickstart

# One command, CPU only, no network: windows, a 2-epoch tiny GRU and the evaluation table on
# the committed sample (about 10 s). See README.md, "Quickstart".
quickstart:
	uv run python scripts/quickstart.py

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest -m "not slow"
