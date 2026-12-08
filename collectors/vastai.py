"""Vast.ai marketplace prices from its public offer search (no API key needed).

Vast.ai is a marketplace, so there is no list price. Each GPU type is reported as the
median USD per GPU-hour over rentable, verified, on-demand offers at collection time.
"""

from __future__ import annotations

import json
import statistics
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from collectors.http import get_json
from engine.models import PriceObservation

PROVIDER = "Vast.ai"
API_URL = "https://console.vast.ai/api/v0/bundles/"
SOURCE_URL = "https://vast.ai/pricing"
MIN_OFFERS = 3
_MILLI = Decimal("0.001")

# ComputeQuote GPU preset slug -> (Vast.ai gpu_name, minimum per-GPU memory in MiB).
# The memory floor separates the 80 GB A100 from the 40 GB part sold under the same name.
GPU_QUERIES: dict[str, tuple[str, int]] = {
    "h100-sxm-80gb": ("H100 SXM", 79_000),
    "a100-sxm-80gb": ("A100 SXM4", 79_000),
    "h200-sxm-141gb": ("H200", 138_000),
    "b200-sxm-180gb": ("B200", 176_000),
}


def query_params(gpu_name: str) -> dict[str, str]:
    q = {
        "gpu_name": {"eq": gpu_name},
        "rentable": {"eq": True},
        "verified": {"eq": True},
        "type": "on-demand",
        "limit": 200,
    }
    return {"q": json.dumps(q)}


def parse(
    payload: dict[str, Any], gpu_slug: str, min_gpu_ram_mib: int, observed_date: date
) -> list[PriceObservation]:
    """Median per-GPU price of the qualifying offers; nothing if fewer than MIN_OFFERS."""
    per_gpu_usd_per_hour = [
        offer["dph_total"] / offer["num_gpus"]
        for offer in payload.get("offers", [])
        if offer.get("rentable")
        and offer.get("verification") == "verified"
        and offer.get("num_gpus", 0) > 0
        and offer.get("gpu_ram", 0) >= min_gpu_ram_mib
        and offer.get("dph_total", 0) > 0
    ]
    if len(per_gpu_usd_per_hour) < MIN_OFFERS:
        return []
    median = Decimal(repr(statistics.median(per_gpu_usd_per_hour))).quantize(_MILLI, ROUND_HALF_UP)
    return [
        PriceObservation(
            provider=PROVIDER,
            gpu_slug=gpu_slug,
            price_usd_per_gpu_hour=median,
            billing=f"marketplace median of {len(per_gpu_usd_per_hour)} verified offers",
            source_url=SOURCE_URL,
            observed_date=observed_date,
        )
    ]


def fetch(observed_date: date) -> list[PriceObservation]:
    out: list[PriceObservation] = []
    for gpu_slug, (gpu_name, min_gpu_ram_mib) in GPU_QUERIES.items():
        payload = get_json(API_URL, query_params(gpu_name))
        out.extend(parse(payload, gpu_slug, min_gpu_ram_mib, observed_date))
    return out
