"""Collector parsing against recorded provider responses, and the runner's fallback."""

import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from collectors import run, runpod, vastai
from engine.models import PriceObservation

FIXTURES = Path(__file__).parent / "fixtures"
DAY = date(2026, 12, 7)


def _fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text())


def test_runpod_maps_exact_skus_and_both_tiers() -> None:
    obs = runpod.parse(_fixture("runpod_gpu_types.json"), DAY)
    by_key = {(o.gpu_slug, o.billing): o.price_usd_per_gpu_hour for o in obs}
    assert by_key[("h100-sxm-80gb", "on-demand, secure cloud")] == Decimal("4.39")
    assert by_key[("h100-sxm-80gb", "on-demand, community cloud")] == Decimal("2.69")
    assert {o.gpu_slug for o in obs} == set(runpod.GPU_ID_TO_SLUG.values())
    assert all(o.provider == "RunPod" and o.observed_date == DAY for o in obs)


def test_runpod_skips_unavailable_tier_and_zero_price() -> None:
    payload = {
        "data": {
            "gpuTypes": [
                {
                    "id": "NVIDIA H200",
                    "secureCloud": True,
                    "communityCloud": False,
                    "securePrice": 5.29,
                    "communityPrice": 0.5,
                },
                {
                    "id": "NVIDIA B200",
                    "secureCloud": True,
                    "communityCloud": True,
                    "securePrice": 0,
                    "communityPrice": 5.98,
                },
                {"id": "NVIDIA H100 PCIe", "secureCloud": True, "securePrice": 2.89},
            ]
        }
    }
    obs = runpod.parse(payload, DAY)
    assert [(o.gpu_slug, o.billing) for o in obs] == [
        ("h200-sxm-141gb", "on-demand, secure cloud"),
        ("b200-sxm-180gb", "on-demand, community cloud"),
    ]


def test_vastai_median_is_per_gpu_over_verified_offers() -> None:
    payload = _fixture("vastai_h100_sxm.json")
    verified = [o for o in payload["offers"] if o["verification"] == "verified"]
    assert 0 < len(verified) < len(payload["offers"])  # the fixture exercises the filter
    per_gpu = sorted(o["dph_total"] / o["num_gpus"] for o in verified)
    (obs,) = vastai.parse(payload, "h100-sxm-80gb", 79_000, DAY)
    assert per_gpu[0] < float(obs.price_usd_per_gpu_hour) < per_gpu[-1]
    assert obs.billing == f"marketplace median of {len(verified)} verified offers"
    assert obs.price_usd_per_gpu_hour == obs.price_usd_per_gpu_hour.quantize(Decimal("0.001"))


def _offer(dph_total: float, num_gpus: int = 1, gpu_ram: int = 81_920) -> dict[str, Any]:
    return {
        "dph_total": dph_total,
        "num_gpus": num_gpus,
        "gpu_ram": gpu_ram,
        "verification": "verified",
        "rentable": True,
    }


def test_vastai_divides_by_gpu_count_and_applies_memory_floor() -> None:
    payload = {"offers": [_offer(8.0, 4), _offer(3.0), _offer(4.0), _offer(0.5, gpu_ram=40_960)]}
    (obs,) = vastai.parse(payload, "a100-sxm-80gb", 79_000, DAY)
    assert obs.price_usd_per_gpu_hour == Decimal("3.000")  # median of 2, 3, 4; 40 GB part dropped


def test_vastai_needs_min_offers() -> None:
    assert vastai.parse({"offers": [_offer(3.0), _offer(4.0)]}, "h100-sxm-80gb", 79_000, DAY) == []


def _obs(provider: str, price: str, day: date) -> PriceObservation:
    return PriceObservation(
        provider=provider,
        gpu_slug="h100-sxm-80gb",
        price_usd_per_gpu_hour=Decimal(price),
        source_url="https://example.test",
        observed_date=day,
    )


def test_collect_keeps_previous_observations_for_a_failed_provider() -> None:
    old = date(2026, 11, 20)
    previous = [_obs("A", "1.00", old), _obs("B", "2.00", old)]

    def boom(_: date) -> list[PriceObservation]:
        raise OSError("network down")

    merged, failed = run.collect(
        previous, DAY, {"A": lambda d: [_obs("A", "1.50", d)], "B": boom, "C": lambda d: []}
    )
    assert failed == ["B", "C"]
    assert {(o.provider, o.price_usd_per_gpu_hour, o.observed_date) for o in merged} == {
        ("A", Decimal("1.50"), DAY),
        ("B", Decimal("2.00"), old),
    }


def test_write_then_read_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "prices.json"
    observations = [_obs("A", "1.50", DAY)]
    run.write_observations(path, observations, datetime(2026, 12, 7, 6, 0, tzinfo=UTC))
    assert run.read_observations(path) == observations
    assert json.loads(path.read_text())["collected_at"] == "2026-12-07T06:00:00+00:00"
    assert run.read_observations(tmp_path / "missing.json") == []


@pytest.mark.parametrize("gpu_slug", sorted(vastai.GPU_QUERIES))
def test_collector_slugs_are_gpu_presets(gpu_slug: str) -> None:
    from engine.presets import GPU_PRESETS

    assert gpu_slug in GPU_PRESETS
    assert set(runpod.GPU_ID_TO_SLUG.values()) <= set(GPU_PRESETS)
