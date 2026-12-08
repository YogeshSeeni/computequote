"""Sensitivity analysis (MODELING.md §10)."""

import pytest

from engine.constants import MATMUL_EFFICIENCY
from engine.cost import gpu_hours_for_run
from engine.models import TrainJob
from engine.presets import GPU_PRESETS, MODEL_PRESETS
from engine.search import search_configs
from engine.sensitivity import sensitivity


def _job(**kw: object) -> TrainJob:
    base: dict[str, object] = {
        "model": MODEL_PRESETS["llama-3-70b"],
        "gpu": GPU_PRESETS["h100-sxm-80gb"],
        "n_gpus": 1024,
        "seq_len": 8192,
        "global_batch_tokens": 8 * 2**20,
        "total_tokens": 10**12,
    }
    return TrainJob.model_validate({**base, **kw})


def _gpu_hours(job: TrainJob, efficiency: float = MATMUL_EFFICIENCY) -> float:
    best = search_configs(job, efficiency).feasible[0]
    assert best.perf is not None
    return gpu_hours_for_run(job, best.perf)[2]


def test_each_case_equals_an_independent_search() -> None:
    job = _job()
    base = _gpu_hours(job)
    cases = {c.label: c for c in sensitivity(job)}
    assert [c.lever for c in sensitivity(job)] == (
        ["gpus"] * 2 + ["batch"] * 2 + ["precision"] + ["efficiency"] * 2 + ["price"] * 2
    )
    double = cases["2,048 GPUs"]
    assert double.gpu_hours is not None
    assert double.gpu_hours == pytest.approx(_gpu_hours(_job(n_gpus=2048)))
    assert double.cost_delta_fraction == pytest.approx(double.gpu_hours / base - 1)
    low = cases["compute efficiency 0.45"]
    assert low.gpu_hours == pytest.approx(_gpu_hours(job, 0.45))


def test_directions() -> None:
    cases = {c.label: c for c in sensitivity(_job())}
    low, high = cases["compute efficiency 0.45"], cases["compute efficiency 0.65"]
    assert low.cost_delta_fraction is not None and high.cost_delta_fraction is not None
    assert low.cost_delta_fraction > 0 > high.cost_delta_fraction
    fp8 = cases["fp8 training"]
    assert fp8.cost_delta_fraction is not None and fp8.cost_delta_fraction < 0
    half, double = cases["512 GPUs"], cases["2,048 GPUs"]
    assert half.wall_clock_delta_fraction is not None
    assert double.wall_clock_delta_fraction is not None
    assert half.wall_clock_delta_fraction > 0 > double.wall_clock_delta_fraction
    assert cases["price +20%"].cost_delta_fraction == 0.2
    assert cases["price -20%"].wall_clock_delta_fraction == 0.0


def test_invalid_and_infeasible_cases_carry_a_reason() -> None:
    a100 = sensitivity(_job(gpu=GPU_PRESETS["a100-sxm-80gb"]))
    (fp8,) = [c for c in a100 if c.lever == "precision"]
    assert fp8.gpu_hours is None and fp8.reason is not None and "fp8" in fp8.reason
    # one sequence per step: halving the batch is no longer a multiple of seq_len
    tiny_batch = sensitivity(
        _job(n_gpus=8, model=MODEL_PRESETS["llama-3-8b"], global_batch_tokens=8192)
    )
    half = next(c for c in tiny_batch if c.lever == "batch")
    assert half.gpu_hours is None and half.reason


def test_no_cases_when_the_scenario_is_infeasible() -> None:
    assert sensitivity(_job(model=MODEL_PRESETS["llama-3.1-405b"], n_gpus=8)) == []
