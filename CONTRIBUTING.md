# Contributing

## Development Setup

```bash
git clone https://github.com/your-username/rag-pipeline.git
cd rag-pipeline
pip install -r requirements.txt
pip install -e ".[dev]"
```

## Code Quality

```bash
make lint    # Run ruff and mypy
make format  # Format with black and isort
make test    # Run tests with coverage
```

## Pull Request Process

1. Create a feature branch from `main`
2. Add tests for new functionality
3. Ensure all tests pass
4. Update documentation if needed
5. Create a pull request

## Commit Messages

Follow conventional commits: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`
