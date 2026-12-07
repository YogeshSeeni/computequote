# ComputeQuote API image (FastAPI + engine). The web app deploys separately from web/.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY engine ./engine
COPY api ./api
COPY data ./data

EXPOSE 8080
CMD ["uv", "run", "--frozen", "--no-dev", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8080"]
