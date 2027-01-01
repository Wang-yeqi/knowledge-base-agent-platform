PYTHON := .venv/bin/python

.PHONY: install up down init-db api test lint check

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

up:
	docker compose up -d mysql redis qdrant

down:
	docker compose down

init-db:
	$(PYTHON) -m scripts.init_db

api:
	$(PYTHON) -m uvicorn app.main:app --reload

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .

check:
	$(PYTHON) scripts/check_env.py
