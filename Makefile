.PHONY: help up down build logs migrate seed test test-backend test-ai-engine test-frontend lint format clean

help:
	@echo "Face Attendance System — common commands"
	@echo ""
	@echo "  make up              Start the full stack (docker compose)"
	@echo "  make down            Stop the full stack"
	@echo "  make build           Rebuild all images"
	@echo "  make logs            Tail logs from all services"
	@echo "  make migrate         Apply Alembic migrations"
	@echo "  make seed            Load sample seed data"
	@echo "  make test            Run all test suites"
	@echo "  make lint            Run all linters"
	@echo "  make format          Auto-format backend + ai-engine Python code"
	@echo "  make clean           Remove containers, volumes, and caches"

up:
	docker compose up -d --build

down:
	docker compose down

build:
	docker compose build --no-cache

logs:
	docker compose logs -f

migrate:
	docker compose exec backend alembic upgrade head

seed:
	docker compose exec -T postgres psql -U $${POSTGRES_USER:-attendance_admin} -d $${POSTGRES_DB:-attendance_db} -f /docker-entrypoint-initdb.d/02-seed.sql

test: test-backend test-ai-engine test-frontend

test-backend:
	cd backend && pytest --cov=app --cov-report=term

test-ai-engine:
	cd ai-engine && pytest -m "not gpu" --cov=src --cov-report=term

test-frontend:
	cd frontend && npm run lint && npm run type-check && npm run build

lint:
	cd backend && ruff check app tests
	cd ai-engine && ruff check src tests
	cd frontend && npm run lint

format:
	cd backend && black app tests && ruff check --fix app tests
	cd ai-engine && ruff check --fix src tests

clean:
	docker compose down -v --remove-orphans
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf frontend/.next frontend/node_modules
