"""Sensitivity of a training estimate to its main inputs (MODELING.md §10). No I/O."""

from __future__ import annotations

from pydantic import ValidationError

from engine.constants import (
    MATMUL_EFFICIENCY,
    SENSITIVITY_EFFICIENCY_VALUES,
    SENSITIVITY_PRICE_DELTAS,
    SENSITIVITY_SCALE_FACTORS,
)
from engine.cost import gpu_hours_for_run
from engine.models import Precision, SensitivityCase, TrainJob
from engine.search import search_configs

Lever = str


def _best_gpu_hours(job: TrainJob, matmul_efficiency: float) -> tuple[float, float] | None:
    """(gpu_hours, wall_clock_s) of the fastest feasible config, or None if nothing fits."""
    outcome = search_configs(job, matmul_efficiency)
    if not outcome.feasible or outcome.feasible[0].perf is None:
        return None
    _, wall_clock_s, gpu_hours = gpu_hours_for_run(job, outcome.feasible[0].perf)
    return gpu_hours, wall_clock_s


def _case(
    lever: Lever,
    label: str,
    base: tuple[float, float],
    job_update: dict[str, object],
    job: TrainJob,
    matmul_efficiency: float = MATMUL_EFFICIENCY,
) -> SensitivityCase:
    try:
        varied = TrainJob.model_validate({**job.model_dump(), **job_update})
    except ValidationError as e:
        reason = "; ".join(err["msg"].removeprefix("Value error, ") for err in e.errors())
        return _empty(lever, label, reason)
    result = _best_gpu_hours(varied, matmul_efficiency)
    if result is None:
        return _empty(lever, label, "no feasible config")
    gpu_hours, wall_clock_s = result
    return SensitivityCase.model_validate(
        {
            "lever": lever,
            "label": label,
            "gpu_hours": gpu_hours,
            "wall_clock_s": wall_clock_s,
            "cost_delta_fraction": gpu_hours / base[0] - 1,
            "wall_clock_delta_fraction": wall_clock_s / base[1] - 1,
        }
    )


def _empty(lever: Lever, label: str, reason: str) -> SensitivityCase:
    return SensitivityCase.model_validate(
        {
            "lever": lever,
            "label": label,
            "gpu_hours": None,
            "wall_clock_s": None,
            "cost_delta_fraction": None,
            "wall_clock_delta_fraction": None,
            "reason": reason,
        }
    )


def sensitivity(job: TrainJob) -> list[SensitivityCase]:
    """§10: re-run the search with one input moved at a time.

    Returns an empty list when the scenario itself has no feasible config.
    """
    base = _best_gpu_hours(job, MATMUL_EFFICIENCY)
    if base is None:
        return []
    cases: list[SensitivityCase] = []
    for factor in SENSITIVITY_SCALE_FACTORS:
        n_gpus = round(job.n_gpus * factor)
        if n_gpus >= 1:
            cases.append(_case("gpus", f"{n_gpus:,} GPUs", base, {"n_gpus": n_gpus}, job))
    for factor in SENSITIVITY_SCALE_FACTORS:
        batch = round(job.global_batch_tokens * factor)
        label = f"{batch / 1e6:.3g}M-token batch"
        cases.append(_case("batch", label, base, {"global_batch_tokens": batch}, job))
    other = Precision.BF16 if job.precision is Precision.FP8 else Precision.FP8
    cases.append(_case("precision", f"{other.value} training", base, {"precision": other}, job))
    for efficiency in SENSITIVITY_EFFICIENCY_VALUES:
        label = f"compute efficiency {efficiency:.2f}"
        cases.append(_case("efficiency", label, base, {}, job, efficiency))
    for delta in SENSITIVITY_PRICE_DELTAS:
        cases.append(
            SensitivityCase.model_validate(
                {
                    "lever": "price",
                    "label": f"price {delta:+.0%}",
                    "gpu_hours": base[0],
                    "wall_clock_s": base[1],
                    "cost_delta_fraction": delta,
                    "wall_clock_delta_fraction": 0.0,
                }
            )
        )
    return cases
