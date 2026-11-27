FROM node:24-bookworm-slim AS ui
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund --fetch-retries=1 --fetch-timeout=35000
COPY frontend/ ./
ARG VITE_API_BASE
ENV VITE_API_BASE=${VITE_API_BASE}
RUN npm run build

FROM ghcr.io/astral-sh/uv:0.8.14 AS uv

FROM python:3.12-slim-bookworm AS app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/backend \
    HF_HOME=/app/models HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app
COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
COPY backend/ ./backend/
COPY scripts/prefetch_models.py ./scripts/
COPY data/ ./data/
COPY reports/ ./reports/
COPY --from=ui /build/dist ./frontend/dist/
ARG INSTALL_JUDGE=0
ARG PREFETCH_MODELS=1
RUN if [ "$INSTALL_JUDGE" = "1" ]; then \
      uv sync --frozen --no-dev --no-cache --extra judge; \
    else uv sync --frozen --no-dev --no-cache; fi \
    && useradd --uid 1000 --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /app/runtime /app/models \
    && if [ "$PREFETCH_MODELS" = "1" ]; then python scripts/prefetch_models.py; fi \
    && chmod -R a+rX /app/backend /app/data /app/reports /app/frontend/dist \
    && chown -R app:app /app/runtime /app/models
USER app
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=100s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','8080')+'/api/v1/health/ready', timeout=4)"
CMD ["sh", "-c", "exec uvicorn rag_engine.main:app --host 0.0.0.0 --port \"${PORT:-8080}\" --workers 1 --no-access-log"]
