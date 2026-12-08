"""Request/response schemas for the HTTP API. Engine models are re-used verbatim."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

from engine.models import (
    ConfigResult,
    CostEstimate,
    GPUSpec,
    InferCostEstimate,
    InferEstimate,
    ModelSpec,
    ParallelConfig,
    Precision,
    Recompute,
    SensitivityCase,
    ZeroStage,
)

ENGINE_VERSION = "0.2.0"


class EstimateRequest(BaseModel):
    """Body for POST /v1/estimate/train and POST /v1/configs/search."""

    model: str | ModelSpec = Field(description="Model preset slug (see /v1/presets) or a full spec")
    gpu: str = Field(description="GPU preset slug, e.g. h100-sxm-80gb")
    n_gpus: int = Field(gt=0, examples=[1024])
    seq_len: int = Field(default=8192, gt=0)
    global_batch_tokens: int = Field(gt=0, examples=[8_388_608])
    total_tokens: int = Field(gt=0, examples=[15_000_000_000_000])
    precision: Precision = Precision.BF16
    zero_stage: ZeroStage | Literal["auto"] = "auto"
    recompute: Recompute | Literal["auto"] = "auto"
    top_k: int = Field(default=5, ge=1, le=50)


class JobSummary(BaseModel):
    model_slug: str | None
    model_name: str
    n_params: int
    gpu_slug: str
    gpu_name: str
    n_gpus: int
    seq_len: int
    global_batch_tokens: int
    total_tokens: int
    precision: Precision


class EstimateResponse(BaseModel):
    """Best feasible config with memory, step time, and cost; alternatives ranked after it."""

    engine_version: str
    job: JobSummary
    best: ConfigResult | None
    cost: CostEstimate | None
    alternatives: list[ConfigResult]
    n_feasible: int
    n_infeasible: int
    infeasible_examples: list[ConfigResult]
    sensitivity: list[SensitivityCase] = Field(
        default_factory=list, description="One input moved at a time (MODELING.md §10)"
    )
    scenario_query: str = Field(description="Query string that reproduces this scenario in the UI")
    search_time_ms: float


class SearchResponse(BaseModel):
    engine_version: str
    job: JobSummary
    feasible: list[ConfigResult]
    infeasible: list[ConfigResult]
    search_time_ms: float


class ModelPreset(BaseModel):
    slug: str
    spec: ModelSpec


class PresetsResponse(BaseModel):
    models: list[ModelPreset]
    gpus: list[GPUSpec]


class PriceRow(BaseModel):
    provider: str
    gpu_slug: str
    billing: str
    price_usd_per_gpu_hour: Decimal
    source_url: str
    observed_date: date
    is_stale: bool


class PricesResponse(BaseModel):
    today: date
    stale_after_days: int
    observations: list[PriceRow]


class ValidationRunRow(BaseModel):
    """One published run: reported GPU-hours against the engine's prediction (MODELING.md §6)."""

    slug: str
    name: str
    gpu_name: str
    n_gpus: int
    seq_len: int
    global_batch_tokens: int
    total_tokens: int
    reported_gpu_hours: float
    predicted_gpu_hours: float
    ratio: float = Field(description="predicted / reported")
    within_tolerance: bool
    parallel: ParallelConfig | None
    mfu: float | None
    source_url: str
    notes: str


class ValidationResponse(BaseModel):
    engine_version: str
    tolerance: float
    n_runs: int
    n_within_tolerance: int
    runs: list[ValidationRunRow]


class InferRequest(BaseModel):
    """Body for POST /v1/estimate/infer."""

    model: str | ModelSpec = Field(description="Model preset slug (see /v1/presets) or a full spec")
    gpu: str = Field(description="GPU preset slug, e.g. h100-sxm-80gb")
    n_gpus: int = Field(gt=0, examples=[8])
    prompt_tokens: int = Field(gt=0, examples=[2000])
    output_tokens: int = Field(gt=0, examples=[500])
    precision: Precision = Precision.BF16
    batch_seqs: int | Literal["auto"] = "auto"
    utilization: float = Field(default=1.0, gt=0, le=1)


class InferResponse(BaseModel):
    """Cheapest feasible replica config with latency, throughput and cost per million tokens."""

    engine_version: str
    model_slug: str | None
    model_name: str
    n_params: int
    gpu_slug: str
    gpu_name: str
    n_gpus: int
    prompt_tokens: int
    output_tokens: int
    best: InferEstimate | None
    cost: InferCostEstimate | None
    configs: list[InferEstimate] = Field(description="Every replica size, feasible first")
