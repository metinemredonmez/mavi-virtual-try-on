.PHONY: dev build test lint deploy

# Development
dev:
	docker-compose -f infrastructure/docker/docker-compose.yml up -d

dev-logs:
	docker-compose -f infrastructure/docker/docker-compose.yml logs -f

stop:
	docker-compose -f infrastructure/docker/docker-compose.yml down

# Build
build:
	docker-compose -f infrastructure/docker/docker-compose.yml build

# Backend
api:
	cd backend && uvicorn app.main:app --reload --port 8000

# Frontend
frontend:
	cd frontend && npm run dev

# ML
ml-train:
	cd ml && python -m training.trainer

# Test
test:
	cd backend && pytest
	cd frontend && npm test

# Lint
lint:
	cd backend && ruff check .
	cd frontend && npm run lint

# Deploy
deploy-staging:
	kubectl apply -f infrastructure/kubernetes/ -n staging

deploy-prod:
	kubectl apply -f infrastructure/kubernetes/ -n production

# Database
db-migrate:
	cd backend && alembic upgrade head

db-rollback:
	cd backend && alembic downgrade -1

# Utilities
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name node_modules -exec rm -rf {} +
	find . -type d -name .next -exec rm -rf {} +
