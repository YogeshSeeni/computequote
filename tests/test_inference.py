"""Inference model (MODELING.md §8): hand-checked arithmetic and invariants."""

from datetime import date
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from engine.constants import FRAMEWORK_OVERHEAD_BYTES, MATMUL_EFFICIENCY
from engine.inference import (
    estimate_inference,
    estimate_inference_config,
    estimate_inference_cost,
    forward_flops_per_token,
    infer_memory,
    kv_cache_bytes_per_seq,
    max_batch_seqs,
    pass_times_s,
    tp_candidates,
)
from engine.models import GPUSpec, InferJob, ModelSpec, Precision, PriceObservation
from engine.presets import GPU_PRESETS, MODEL_PRESETS

# A model and GPU with round numbers so every figure below can be checked by hand.
TINY = ModelSpec(
    name="tiny", n_layers=2, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, vocab_size=1000
)
GPU = GPUSpec(
    slug="test-gpu",
    name="Test GPU",
    memory_bytes=FRAMEWORK_OVERHEAD_BYTES + 1_000_000,
    peak_flops_per_s_bf16=1e9,
    peak_flops_per_s_fp8=2e9,
    hbm_bandwidth_bytes_per_s=1e6,
    nvlink_bandwidth_bytes_per_s=1e6,
    gpus_per_node=4,
    internode_bandwidth_bytes_per_s=1e5,
)
H100 = GPU_PRESETS["h100-sxm-80gb"]


def _job(**kw: object) -> InferJob:
    base: dict[str, object] = {
        "model": TINY,
        "gpu": GPU,
        "n_gpus": 4,
        "prompt_tokens": 100,
        "output_tokens": 20,
    }
    return InferJob.model_validate({**base, **kw})


def test_tiny_param_count() -> None:
    # attn 2*64*64 + 2*64*32 = 12288; ffn 3*64*128 = 24576; norm 128; x2 layers; emb 2*1000*64
    assert TINY.n_params == 2 * (12288 + 24576 + 128) + 128_000 == 201_984


def test_kv_cache_and_memory_by_hand() -> None:
    # d_kv = 2 heads * 16 = 32; 2 (K,V) * 2 layers * 32 * 120 tokens * 2 bytes
    assert kv_cache_bytes_per_seq(TINY, 120) == 30_720
    mem = infer_memory(_job(), tp=1, batch_seqs=3)
    assert mem.weights_bytes == 403_968
    assert mem.kv_cache_bytes == 92_160
    assert mem.total_bytes == FRAMEWORK_OVERHEAD_BYTES + 496_128
    assert mem.fits
    # free = 1_000_000 - 403_968 = 596_032 bytes -> 19 sequences at tp=1
    assert max_batch_seqs(_job(), 1) == 596_032 // 30_720 == 19
    # tp=2: free per GPU 1_000_000 - 201_984, doubled, over the same per-sequence cache
    assert max_batch_seqs(_job(), 2) == (798_016 * 2) // 30_720 == 51


def test_decode_pass_times_by_hand() -> None:
    job = _job()
    assert forward_flops_per_token(TINY, 110) == 2 * 201_984 + 4 * 2 * 110 * 64 == 460_288
    t_compute, t_hbm, t_tp = pass_times_s(
        job, tp=1, batch_seqs=3, new_tokens_per_seq=1, context_tokens=110
    )
    assert t_compute == pytest.approx(3 * 460_288 / (1e9 * MATMUL_EFFICIENCY))
    # weights 403_968 bytes + KV 3 * 2*2*32*110*2 = 84_480 bytes, over 1e6 bytes/s
    assert t_hbm == pytest.approx(0.488448)
    assert t_tp == 0.0
    _, t_hbm2, t_tp2 = pass_times_s(
        job, tp=2, batch_seqs=3, new_tokens_per_seq=1, context_tokens=110
    )
    assert t_hbm2 == pytest.approx(0.488448 / 2)
    # 2 collectives * 2 layers * [2*(1/2) * 3 tokens * 64 * 2 bytes] / 1e6
    assert t_tp2 == pytest.approx(2 * 2 * 384 / 1e6)


def test_throughput_and_cost_by_hand() -> None:
    job = _job(batch_seqs=3)
    est = estimate_inference_config(job, tp=1)
    assert est.feasible and est.batch_seqs == 3 and est.max_batch_seqs == 19
    assert est.decode_bound == "memory-bandwidth"
    assert est.decode_step_time_s == pytest.approx(0.488448)
    # prefill: compute 3*100*(403_968 + 4*2*100*64)/(1e9*0.55) vs hbm (403_968 + 76_800)/1e6
    assert est.prefill_time_s == pytest.approx(0.480768)
    assert est.request_time_s == pytest.approx(0.480768 + 20 * 0.488448)
    assert est.time_to_first_token_s == pytest.approx(0.480768 + 0.488448)
    per_replica = 3 * 20 / est.request_time_s
    assert est.output_tokens_per_s_per_replica == pytest.approx(per_replica)
    assert est.output_tokens_per_s_total == pytest.approx(4 * per_replica)
    assert est.gpu_hours_per_million_output_tokens == pytest.approx(1e6 / per_replica / 3600)

    price = PriceObservation(
        provider="P",
        gpu_slug="test-gpu",
        price_usd_per_gpu_hour=Decimal("2.00"),
        source_url="https://example.test",
        observed_date=date(2026, 12, 7),
    )
    cost = estimate_inference_cost(job, est, [price], date(2026, 12, 8))
    (row,) = cost.by_provider
    expected = (Decimal(repr(est.gpu_hours_per_million_output_tokens)) * 2).quantize(
        Decimal("0.0001")
    )
    assert row.usd_per_million_output_tokens == expected == cost.min_usd_per_million_output_tokens
    # 20 of 120 tokens are output
    assert float(row.usd_per_million_total_tokens) == pytest.approx(float(expected) / 6, abs=1e-4)
    assert row.is_stale is False


def test_utilization_scales_cost_not_latency() -> None:
    full = estimate_inference_config(_job(batch_seqs=3), tp=1)
    half = estimate_inference_config(_job(batch_seqs=3, utilization=0.5), tp=1)
    assert half.decode_step_time_s == full.decode_step_time_s
    assert half.gpu_hours_per_million_output_tokens == pytest.approx(
        2 * full.gpu_hours_per_million_output_tokens
    )


def test_infeasible_when_weights_do_not_fit_and_when_batch_is_too_large() -> None:
    job = InferJob(
        model=MODEL_PRESETS["llama-3.1-405b"],
        gpu=H100,
        n_gpus=8,
        prompt_tokens=1000,
        output_tokens=100,
    )
    results = estimate_inference(job)
    assert results and not any(r.feasible for r in results)
    assert all(r.reason and "weights" in r.reason for r in results)

    too_big = estimate_inference_config(_job(batch_seqs=20), tp=1)
    assert not too_big.feasible and too_big.reason is not None
    assert "at most 19" in too_big.reason


def test_reason_for_weights_not_fitting_ignores_the_requested_batch() -> None:
    """Found by the acceptance run: the message quoted memory for the whole requested batch."""
    base = {
        "model": MODEL_PRESETS["llama-3-70b"],
        "gpu": H100,
        "n_gpus": 8,
        "prompt_tokens": 2000,
        "output_tokens": 500,
    }
    auto = estimate_inference_config(InferJob.model_validate(base), tp=1)
    huge = estimate_inference_config(InferJob.model_validate({**base, "batch_seqs": 100_000}), 1)
    assert auto.reason is not None and "136.2 GiB" in auto.reason
    assert huge.reason == auto.reason
    fits_weights = estimate_inference_config(
        InferJob.model_validate({**base, "batch_seqs": 100_000}), tp=4
    )
    assert fits_weights.reason is not None and "at most 226" in fits_weights.reason


def test_fp8_halves_weights_and_fits_405b_in_one_node() -> None:
    job = InferJob(
        model=MODEL_PRESETS["llama-3.1-405b"],
        gpu=H100,
        n_gpus=8,
        prompt_tokens=1000,
        output_tokens=100,
        precision=Precision.FP8,
    )
    best = estimate_inference(job)[0]
    assert best.feasible and best.tp == 8
    bf16 = infer_memory(job.model_copy(update={"precision": Precision.BF16}), 8, 1)
    assert infer_memory(job, 8, 1).weights_bytes * 2 == pytest.approx(bf16.weights_bytes, abs=1)


def test_tp_candidates_respect_node_heads_and_gpu_count() -> None:
    assert tp_candidates(_job()) == [1, 2]  # 4 | 4 but 4 does not divide h_kv = 2
    assert tp_candidates(_job(n_gpus=1)) == [1]


def test_ranking_puts_feasible_first_then_cheapest() -> None:
    job = InferJob(
        model=MODEL_PRESETS["llama-3-70b"],
        gpu=H100,
        n_gpus=8,
        prompt_tokens=2000,
        output_tokens=500,
    )
    results = estimate_inference(job)
    feasible = [r for r in results if r.feasible]
    assert feasible and results[: len(feasible)] == feasible
    costs = [r.gpu_hours_per_million_output_tokens for r in feasible]
    assert costs == sorted(costs)
    assert not estimate_inference_config(job, 1).feasible  # 141 GB of bf16 weights on one H100


def test_invalid_jobs_are_rejected() -> None:
    with pytest.raises(ValueError, match="fp8"):
        _job(gpu=GPU_PRESETS["a100-sxm-80gb"], precision="fp8")
    with pytest.raises(ValueError, match="batch_seqs"):
        _job(batch_seqs=0)


@settings(max_examples=150, deadline=None)
@given(
    model=st.sampled_from(sorted(MODEL_PRESETS)),
    gpu=st.sampled_from(sorted(GPU_PRESETS)),
    prompt=st.integers(1, 32_000),
    output=st.integers(1, 4_000),
    batch=st.one_of(st.just("auto"), st.integers(1, 512)),
)
def test_invariants(model: str, gpu: str, prompt: int, output: int, batch: object) -> None:
    job = InferJob.model_validate(
        {
            "model": MODEL_PRESETS[model],
            "gpu": GPU_PRESETS[gpu],
            "n_gpus": 8,
            "prompt_tokens": prompt,
            "output_tokens": output,
            "batch_seqs": batch,
        }
    )
    for r in estimate_inference(job):
        assert r.decode_step_time_s == pytest.approx(
            max(r.decode_compute_time_s, r.decode_hbm_time_s) + r.decode_tp_comm_time_s
        )
        assert r.time_to_first_token_s <= r.request_time_s + 1e-12
        assert r.output_tokens_per_s_per_replica <= r.batch_seqs / r.decode_step_time_s + 1e-9
        assert r.feasible == (r.memory.fits and r.reason is None)
        if r.feasible:
            assert r.batch_seqs <= r.max_batch_seqs
            assert r.memory.total_bytes <= job.gpu.memory_bytes
        # a larger replica never holds fewer sequences
    limits = [max_batch_seqs(job, tp) for tp in tp_candidates(job)]
    assert limits == sorted(limits)
