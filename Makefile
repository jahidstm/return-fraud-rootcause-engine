.PHONY: setup lint sql-lint test dbt-build clean

setup:
	python -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -e ".[dev]"

lint:
	.venv/bin/ruff check .

sql-lint:
	.venv/bin/sqlfluff lint dbt_project/models

test:
	.venv/bin/pytest -v

dbt-build:
	cd dbt_project && ../.venv/bin/dbt build

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__
