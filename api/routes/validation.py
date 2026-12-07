"""GET /v1/validation."""

from __future__ import annotations

from functools import lru_cache

from fastapi import APIRouter

from api.schemas import ENGINE_VERSION, ValidationResponse, ValidationRunRow
from engine.presets import GPU_PRESETS
from engine.validation import TOLERANCE, validate_all

router = APIRouter(tags=["validation"])


@lru_cache(maxsize=1)
def _validation() -> ValidationResponse:
    rows = validate_all()
    return ValidationResponse(
        engine_version=ENGINE_VERSION,
        tolerance=TOLERANCE,
        n_runs=len(rows),
        n_within_tolerance=sum(r.within_tolerance for r in rows),
        runs=[
            ValidationRunRow(
                slug=r.run.slug,
                name=r.run.name,
                gpu_name=GPU_PRESETS[r.run.gpu_slug].name,
                n_gpus=r.run.n_gpus,
                seq_len=r.run.seq_len,
                global_batch_tokens=r.run.global_batch_tokens,
                total_tokens=r.run.total_tokens,
                reported_gpu_hours=r.run.reported_gpu_hours,
                predicted_gpu_hours=r.predicted_gpu_hours,
                ratio=r.ratio,
                within_tolerance=r.within_tolerance,
                parallel=r.best.parallel if r.best else None,
                mfu=r.best.perf.mfu if r.best and r.best.perf else None,
                source_url=r.run.source_url,
                notes=r.run.notes,
            )
            for r in rows
        ],
    )


@router.get("/validation", response_model=ValidationResponse)
def validation() -> ValidationResponse:
    """Predicted vs reported GPU-hours for every published run the engine is checked against."""
    return _validation()
