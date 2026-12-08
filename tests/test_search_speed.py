"""Proposal success metric: config search p95 under 1 s."""

import statistics
from time import perf_counter

from engine.models import TrainJob
from engine.presets import GPU_PRESETS, MODEL_PRESETS
from engine.search import search_configs

P95_BUDGET_S = 1.0
CLUSTER_SIZES = (8, 64, 1024, 16384)


def test_search_p95_under_one_second_across_presets() -> None:
    durations_s: list[float] = []
    for model in MODEL_PRESETS.values():
        for gpu in GPU_PRESETS.values():
            for n_gpus in CLUSTER_SIZES:
                job = TrainJob(
                    model=model,
                    gpu=gpu,
                    n_gpus=n_gpus,
                    seq_len=8192,
                    global_batch_tokens=16 * 2**20,
                    total_tokens=10**12,
                )
                t0 = perf_counter()
                search_configs(job)
                durations_s.append(perf_counter() - t0)
    p95_s = statistics.quantiles(durations_s, n=20)[-1]
    print(f"search over {len(durations_s)} jobs: p95 {p95_s * 1000:.1f} ms")
    assert len(durations_s) == len(MODEL_PRESETS) * len(GPU_PRESETS) * len(CLUSTER_SIZES)
    assert p95_s < P95_BUDGET_S
