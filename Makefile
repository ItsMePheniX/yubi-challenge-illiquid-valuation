BACKEND := src/backend
UV := uv run --project $(BACKEND)
IMAGE := illiquid:latest
TEST_IMAGE := illiquid-test:latest
DOCKER_RUN := docker run --rm -u $$(id -u):$$(id -g)

.PHONY: test test-full generate run run-local value backtest-local docker-build docker-test docker-test-full serve serve-local

test:
	$(UV) pytest

test-full:
	$(UV) pytest -m "slow or not slow"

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

docker-test-full:
	docker build --target test -t $(TEST_IMAGE) .
	docker run --rm $(TEST_IMAGE) pytest -m "slow or not slow"

serve: docker-build
	docker run --rm -p 8000:8000 -v illiquid-runs:/data/runs $(IMAGE) illiquid serve --host 0.0.0.0 --port 8000 --runs-dir /data/runs --bootstrap

serve-local:
	$(UV) illiquid serve --port 8000 --bootstrap
