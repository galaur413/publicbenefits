.PHONY: install ingest serve test eval lint

install:
	pip install -e ".[dev]"

ingest:
	python -m pbere.ingestion.ingest

serve:
	uvicorn web.app:app --reload --host 0.0.0.0 --port 8000

test:
	pytest tests/unit -v

test-integration:
	pytest tests/integration -v

eval:
	pytest tests/eval -v -s

lint:
	ruff check src/ tests/ web/
	ruff format --check src/ tests/ web/

format:
	ruff format src/ tests/ web/
