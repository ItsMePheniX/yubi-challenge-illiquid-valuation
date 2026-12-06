BACKEND := src/backend
WEB := src/frontend
UV := uv run --project $(BACKEND)
IMAGE := illiquid:latest
TEST_IMAGE := illiquid-test:latest
APP_IMAGE := illiquid-app:latest
WEB_TEST_IMAGE := illiquid-web-test:latest
DOCKER_RUN := docker run --rm -u $$(id -u):$$(id -g)

.PHONY: test test-full generate run run-local value backtest-local docker-build docker-test docker-test-full serve serve-local test-backend test-web web-install gen-api web-build web-dev

test: test-backend test-web

test-backend:
	$(UV) pytest

test-full: test-web
	$(UV) pytest -m "slow or not slow"

$(WEB)/node_modules: $(WEB)/package-lock.json
	cd $(WEB) && npm ci --no-audit --no-fund
	touch $@

web-install: $(WEB)/node_modules

test-web: $(WEB)/node_modules
	cd $(WEB) && npm test

# Regenerate the frontend contract after any API schema change (tests/backend/api/test_static.py enforces it).
gen-api: $(WEB)/node_modules
	$(UV) illiquid openapi --out $(WEB)/openapi.json
	cd $(WEB) && npm run gen:api

web-build: $(WEB)/node_modules
	cd $(WEB) && npm run build

# Vite dev server with hot reload; proxies /api to a backend on :8000 (run `make serve-local` alongside).
web-dev: $(WEB)/node_modules
	cd $(WEB) && npm run dev

generate:
	$(UV) illiquid generate --out data/sample --seed 42 --scenario base

docker-build:
	docker build --target runtime -t $(IMAGE) .

run: docker-build
	mkdir -p outputs
	$(DOCKER_RUN) -v "$(CURDIR)/outputs:/app/outputs" $(IMAGE) illiquid run --out /app/outputs --seed 42 --scenario base

run-local:
	$(UV) illiquid run --out outputs --seed 42 --scenario base

value: docker-build
	@test -n "$(DATA)" || (echo "usage: make value DATA=/path/to/inputs" && exit 2)
	mkdir -p outputs/value
	$(DOCKER_RUN) -v "$(abspath $(DATA)):/data:ro" -v "$(CURDIR)/outputs/value:/app/outputs" $(IMAGE) illiquid value --data /data --out /app/outputs

backtest-local:
	$(UV) illiquid backtest --data data/sample --out outputs/backtest

docker-test:
	docker build --target test -t $(TEST_IMAGE) .
	docker run --rm $(TEST_IMAGE) pytest
	docker build --target web-test -t $(WEB_TEST_IMAGE) .
	docker run --rm $(WEB_TEST_IMAGE)

docker-test-full:
	docker build --target test -t $(TEST_IMAGE) .
	docker run --rm $(TEST_IMAGE) pytest -m "slow or not slow"
	docker build --target web-test -t $(WEB_TEST_IMAGE) .
	docker run --rm $(WEB_TEST_IMAGE)

serve:
	docker build --target app -t $(APP_IMAGE) .
	docker run --rm -p 8000:8000 -v illiquid-runs:/data/runs $(APP_IMAGE)

serve-local: web-build
	$(UV) illiquid serve --port 8000 --bootstrap --static-dir $(WEB)/dist
