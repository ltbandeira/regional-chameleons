.PHONY: setup check-env generate validate select translate collect clean format lint

setup:
	uv sync

check-env:
	uv run python -m regional_chameleons.config

generate:
	uv run python scripts/generate_pairs.py

validate:
	uv run python scripts/validate_pairs.py

select:
	uv run python scripts/select_pairs.py

translate:
	uv run python scripts/translate_pairs.py

collect:
	uv run python scripts/collect_responses.py

format:
	uv run ruff check --select I --fix .
	uv run ruff format .

lint:
	uv run ruff check .
	uv run ruff format --check .

clean:
	find . -name .venv -prune -o -type d \
		\( -name "__pycache__" \
		-o -name ".ipynb_checkpoints" \
		-o -name ".ruff_cache" \
		-o -name ".mypy_cache" \
		-o -name "*.egg-info" \) \
		-prune -exec rm -rf {} +
