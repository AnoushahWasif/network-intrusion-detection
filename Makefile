.PHONY: install lint format test data-pin data-check binary multiclass

install:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

# Once, after downloading the two CSVs by hand: record their SHA-256 in config/data.sha256
data-pin:
	uv run python -m nids.data pin

data-check:
	uv run python -m nids.data check

# Day 4: binary detection at 1% FPR on validation, with and without TTL
binary:
	uv run python -m nids.models

# Day 5: attack category per flow on validation, with and without TTL
multiclass:
	uv run python -m nids.multiclass
