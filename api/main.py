"""ComputeQuote HTTP API. Run: uv run uvicorn api.main:app --reload --port 8000"""

from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import configs, estimate, infer, meta, validation
from api.schemas import ENGINE_VERSION

app = FastAPI(
    title="ComputeQuote API",
    version=ENGINE_VERSION,
    description=(
        "Predicts memory feasibility, parallelism config, step time, GPU-hours and cost "
        "for dense-transformer training runs, and latency, throughput and cost per million "
        "tokens for serving. Deterministic engine, no LLM at runtime."
    ),
)

LOCAL_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]


def allowed_origins(env_value: str | None) -> list[str]:
    """Local dev origins plus the comma-separated COMPUTEQUOTE_CORS_ORIGINS."""
    extra = [o.strip().rstrip("/") for o in (env_value or "").split(",") if o.strip()]
    return [*LOCAL_ORIGINS, *extra]


app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins(os.environ.get("COMPUTEQUOTE_CORS_ORIGINS")),
    allow_origin_regex=os.environ.get("COMPUTEQUOTE_CORS_ORIGIN_REGEX"),
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(meta.router)
app.include_router(estimate.router, prefix="/v1")
app.include_router(infer.router, prefix="/v1")
app.include_router(configs.router, prefix="/v1")
app.include_router(validation.router, prefix="/v1")
