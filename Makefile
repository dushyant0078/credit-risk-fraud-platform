.PHONY: install format lint test train api dashboard docker-up docker-down

install:
	poetry install

format:
	poetry run black .
	poetry run isort .

lint:
	poetry run ruff check .
	poetry run mypy src api

test:
	poetry run pytest

api:
	poetry run uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

dashboard:
	poetry run streamlit run dashboard/app.py

docker-up:
	docker compose -f docker/docker-compose.yml up --build

docker-down:
	docker compose -f docker/docker-compose.yml down
