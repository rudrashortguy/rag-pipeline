.PHONY: install install-dev test coverage lint format clean build

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"
	pip install -r requirements.txt

test:
	python -m pytest tests/ -v

coverage:
	python -m pytest tests/ --cov=rag_pipeline --cov-report=html --cov-report=term-missing

lint:
	ruff check src/ tests/
	mypy src/ --ignore-missing-imports

format:
	black src/ tests/
	isort src/ tests/

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache .coverage htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

build: clean
	python -m build

serve:
	uvicorn rag_pipeline.api.server:app --host 0.0.0.0 --port 8000 --reload

serve-prod:
	uvicorn rag_pipeline.api.server:app --host 0.0.0.0 --port 8000 --workers 4
