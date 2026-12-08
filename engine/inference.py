"""Inference (serving) model for a dense decoder-only transformer (MODELING.md §8).

Pure functions, no I/O. One replica is `tp` GPUs holding one copy of the weights and
serving `batch_seqs` sequences at once: a prefill pass over the prompt, then one decode
step per output token. Each pass is a roofline `max(t_compute, t_hbm)` plus
tensor-parallel communication.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from engine.constants import (
    FRAMEWORK_OVERHEAD_BYTES,
    INFERENCE_MAX_BATCH_SEQS,
    KV_CACHE_BYTES_PER_ELEMENT,
    MATMUL_EFFICIENCY,
)
from engine.models import (
    InferCostEstimate,
    InferEstimate,
    InferJob,
    InferMemory,
    InferProviderCost,
    ModelSpec,
    Precision,
    PriceObservation,
)
from engine.prices import is_stale

_PRICE_QUANTUM = Decimal("0.0001")
_SECONDS_PER_HOUR = 3600


def weight_bytes_per_param(precision: Precision) -> int:
    """§8.1: bf16 weights are 2 bytes; fp8 serving uses 1-byte weights."""
    return 1 if precision is Precision.FP8 else 2


def kv_cache_bytes_per_seq(model: ModelSpec, context_tokens: int) -> int:
    """§8.1: K and V for every layer and cached token, `2·L·d_kv·c·2` bytes."""
    return 2 * model.n_layers * model.d_kv * context_tokens * KV_CACHE_BYTES_PER_ELEMENT


def infer_memory(job: InferJob, tp: int, batch_seqs: int) -> InferMemory:
    """§8.1: per-GPU weights, KV cache at full context for the whole batch, overhead."""
    weights = job.model.n_params * weight_bytes_per_param(job.precision)
    kv_cache = batch_seqs * kv_cache_bytes_per_seq(job.model, job.context_tokens)
    return InferMemory(
        weights_bytes=math.ceil(weights / tp),
        kv_cache_bytes=math.ceil(kv_cache / tp),
        overhead_bytes=FRAMEWORK_OVERHEAD_BYTES,
        capacity_bytes=job.gpu.memory_bytes,
    )


def max_batch_seqs(job: InferJob, tp: int) -> int:
    """§8.1: most sequences whose full-context KV cache fits beside the weights (0 if none)."""
    empty = infer_memory(job, tp, 0)
    free_bytes_per_gpu = empty.capacity_bytes - empty.total_bytes
    if free_bytes_per_gpu < 0:
        return 0
    return free_bytes_per_gpu * tp // kv_cache_bytes_per_seq(job.model, job.context_tokens)


def forward_flops_per_token(model: ModelSpec, context_tokens: float) -> float:
    """§8.2: one forward pass per token, `2·N_active + 4·L·c·d` (the forward third of §3.1)."""
    return 2 * model.n_active_params + 4 * model.n_layers * context_tokens * model.d_model


def pass_times_s(
    job: InferJob, tp: int, batch_seqs: int, new_tokens_per_seq: int, context_tokens: float
) -> tuple[float, float, float]:
    """§8.2: `(t_compute, t_hbm, t_tp)` for one forward pass of the batch.

    The pass computes `new_tokens_per_seq` tokens per sequence against `context_tokens`
    of context. The HBM floor reads every weight once and the batch's KV cache once.
    """
    model = job.model
    new_tokens = batch_seqs * new_tokens_per_seq
    flops_per_gpu = new_tokens * forward_flops_per_token(model, context_tokens) / tp
    t_compute = flops_per_gpu / (job.gpu.peak_flops_per_s(job.precision) * MATMUL_EFFICIENCY)

    weights_bytes = model.n_params * weight_bytes_per_param(job.precision)
    kv_bytes = batch_seqs * 2 * model.n_layers * model.d_kv * context_tokens
    kv_bytes *= KV_CACHE_BYTES_PER_ELEMENT
    t_hbm = (weights_bytes + kv_bytes) / tp / job.gpu.hbm_bandwidth_bytes_per_s

    t_tp = 0.0
    if tp > 1:
        per_collective = 2 * (tp - 1) / tp * new_tokens * model.d_model * 2
        t_tp = 2 * model.n_layers * per_collective / job.gpu.nvlink_bandwidth_bytes_per_s
    return t_compute, t_hbm, t_tp


def tp_candidates(job: InferJob) -> list[int]:
    """§8.3: replica sizes: `tp | gpus_per_node`, `tp | h_kv`, `tp ≤ n_gpus`."""
    return [
        tp
        for tp in range(1, job.gpu.gpus_per_node + 1)
        if job.gpu.gpus_per_node % tp == 0 and job.model.n_kv_heads % tp == 0 and tp <= job.n_gpus
    ]


def estimate_inference_config(job: InferJob, tp: int) -> InferEstimate:
    """§8.1–§8.4: one replica size, with the batch from the job or the largest that fits."""
    limit = max_batch_seqs(job, tp)
    reason: str | None = None
    if job.batch_seqs == "auto":
        batch = max(1, min(limit, INFERENCE_MAX_BATCH_SEQS))
    else:
        batch = job.batch_seqs
    memory = infer_memory(job, tp, batch)
    if not memory.fits:
        if limit == 0:
            one_seq = infer_memory(job, tp, 1)
            reason = (
                f"weights plus one sequence of KV cache need {one_seq.total_bytes / 2**30:.1f} GiB "
                f"per GPU at tp={tp}, capacity is {one_seq.capacity_bytes / 2**30:.1f} GiB"
            )
        else:
            reason = f"KV cache for {batch} sequences does not fit at tp={tp}; at most {limit} fit"

    # §8.2 prefill: every prompt token against the prompt.
    c_pre, h_pre, tp_pre = pass_times_s(job, tp, batch, job.prompt_tokens, job.prompt_tokens)
    prefill_time_s = max(c_pre, h_pre) + tp_pre
    # §8.2 decode: one token per sequence at the mean context over the generation.
    mean_context = job.prompt_tokens + job.output_tokens / 2
    c_dec, h_dec, tp_dec = pass_times_s(job, tp, batch, 1, mean_context)
    decode_step_time_s = max(c_dec, h_dec) + tp_dec

    # §8.4
    request_time_s = prefill_time_s + job.output_tokens * decode_step_time_s
    per_replica = batch * job.output_tokens / request_time_s
    n_replicas = job.n_gpus // tp
    gpu_seconds_per_output_token = tp / per_replica / job.utilization
    return InferEstimate(
        tp=tp,
        n_replicas=n_replicas,
        batch_seqs=batch,
        max_batch_seqs=limit,
        memory=memory,
        prefill_time_s=prefill_time_s,
        decode_step_time_s=decode_step_time_s,
        decode_compute_time_s=c_dec,
        decode_hbm_time_s=h_dec,
        decode_tp_comm_time_s=tp_dec,
        decode_bound="compute" if c_dec >= h_dec else "memory-bandwidth",
        time_to_first_token_s=prefill_time_s + decode_step_time_s,
        request_time_s=request_time_s,
        output_tokens_per_s_per_seq=1 / decode_step_time_s,
        output_tokens_per_s_per_replica=per_replica,
        output_tokens_per_s_total=per_replica * n_replicas * job.utilization,
        gpu_hours_per_million_output_tokens=gpu_seconds_per_output_token * 1e6 / _SECONDS_PER_HOUR,
        reason=reason,
    )


def estimate_inference(job: InferJob) -> list[InferEstimate]:
    """§8.3: every replica size, feasible first, cheapest GPU-hours per token first."""
    results = [estimate_inference_config(job, tp) for tp in tp_candidates(job)]
    return sorted(
        results, key=lambda r: (not r.feasible, r.gpu_hours_per_million_output_tokens, r.tp)
    )


def estimate_inference_cost(
    job: InferJob,
    estimate: InferEstimate,
    prices: Sequence[PriceObservation],
    today: date,
) -> InferCostEstimate:
    """§8.5: dollars per million tokens on every observation for the job's GPU."""
    gpu_hours = Decimal(repr(estimate.gpu_hours_per_million_output_tokens))
    output_share = Decimal(job.output_tokens) / Decimal(job.context_tokens)
    rows = []
    for obs in prices:
        if obs.gpu_slug != job.gpu.slug:
            continue
        per_output = gpu_hours * obs.price_usd_per_gpu_hour
        rows.append(
            InferProviderCost(
                provider=obs.provider,
                billing=obs.billing,
                price_usd_per_gpu_hour=obs.price_usd_per_gpu_hour,
                usd_per_million_output_tokens=per_output.quantize(_PRICE_QUANTUM, ROUND_HALF_UP),
                usd_per_million_total_tokens=(per_output * output_share).quantize(
                    _PRICE_QUANTUM, ROUND_HALF_UP
                ),
                observed_date=obs.observed_date,
                is_stale=is_stale(obs, today),
                source_url=obs.source_url,
            )
        )
    rows.sort(key=lambda r: r.usd_per_million_output_tokens)
    costs = [r.usd_per_million_output_tokens for r in rows]
    median = statistics.median(costs).quantize(_PRICE_QUANTUM, ROUND_HALF_UP) if costs else None
    return InferCostEstimate(
        gpu_hours_per_million_output_tokens=estimate.gpu_hours_per_million_output_tokens,
        by_provider=rows,
        min_usd_per_million_output_tokens=costs[0] if costs else None,
        median_usd_per_million_output_tokens=median,
    )
