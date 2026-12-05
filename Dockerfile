# syntax=docker/dockerfile:1.7
# Illiquid bond valuation: runtime image (Python) and test image.
# Base images are pinned by digest; Python dependencies come from src/backend/uv.lock (hashes).

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS runtime
COPY --from=ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONHASHSEED=0 \
    PYTHONDONTWRITEBYTECODE=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1=14.2.0-19 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY src/backend/pyproject.toml src/backend/uv.lock src/backend/.python-version src/backend/
RUN uv sync --frozen --no-dev --no-install-project --project src/backend
COPY src/backend/illiquid src/backend/illiquid
RUN uv sync --frozen --no-dev --project src/backend
EXPOSE 8000
CMD ["illiquid", "run", "--out", "/app/outputs"]

FROM runtime AS test
RUN uv sync --frozen --project src/backend
COPY pytest.ini ./
COPY tests tests
CMD ["pytest"]
