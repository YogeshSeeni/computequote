"""POST /v1/estimate/infer."""

from __future__ import annotations

from datetime import date

from fastapi import APIRouter, HTTPException
from pydantic import ValidationError

from api.prices import current_prices
from api.schemas import ENGINE_VERSION, InferRequest, InferResponse
from engine.inference import estimate_inference, estimate_inference_cost
from engine.models import InferJob
from engine.presets import GPU_PRESETS, MODEL_PRESETS

router = APIRouter(tags=["estimate"])


def build_infer_job(req: InferRequest) -> tuple[InferJob, str | None]:
    if isinstance(req.model, str):
        spec = MODEL_PRESETS.get(req.model)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"unknown model preset '{req.model}'")
        model_slug: str | None = req.model
    else:
        spec, model_slug = req.model, None
    gpu = GPU_PRESETS.get(req.gpu)
    if gpu is None:
        raise HTTPException(status_code=404, detail=f"unknown gpu preset '{req.gpu}'")
    try:
        job = InferJob(
            model=spec,
            gpu=gpu,
            n_gpus=req.n_gpus,
            prompt_tokens=req.prompt_tokens,
            output_tokens=req.output_tokens,
            precision=req.precision,
            batch_seqs=req.batch_seqs,
            utilization=req.utilization,
        )
    except ValidationError as e:
        messages = [f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()]
        raise HTTPException(status_code=422, detail=messages) from e
    return job, model_slug


@router.post("/estimate/infer", response_model=InferResponse)
def estimate_infer(req: InferRequest) -> InferResponse:
    """Replica size, batch, latency, tokens per second and dollars per million tokens."""
    job, model_slug = build_infer_job(req)
    configs = estimate_inference(job)
    best = configs[0] if configs and configs[0].feasible else None
    cost = None
    if best is not None:
        cost = estimate_inference_cost(job, best, current_prices(), date.today())
    return InferResponse(
        engine_version=ENGINE_VERSION,
        model_slug=model_slug,
        model_name=job.model.name,
        n_params=job.model.n_params,
        gpu_slug=job.gpu.slug,
        gpu_name=job.gpu.name,
        n_gpus=job.n_gpus,
        prompt_tokens=job.prompt_tokens,
        output_tokens=job.output_tokens,
        best=best,
        cost=cost,
        configs=configs,
    )
