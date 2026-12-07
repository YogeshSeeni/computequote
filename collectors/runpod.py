"""RunPod list prices from its public GraphQL `gpuTypes` query (no API key needed)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from collectors.http import post_json
from engine.models import PriceObservation

PROVIDER = "RunPod"
API_URL = "https://api.runpod.io/graphql"
SOURCE_URL = "https://www.runpod.io/pricing"
QUERY = (
    "query { gpuTypes { id displayName memoryInGb secureCloud communityCloud "
    "securePrice communityPrice } }"
)

# RunPod gpuTypes.id -> ComputeQuote GPU preset slug. Only exact SKU matches are mapped
# (PCIe and NVL variants are different parts with different interconnect and memory).
GPU_ID_TO_SLUG: dict[str, str] = {
    "NVIDIA H100 80GB HBM3": "h100-sxm-80gb",
    "NVIDIA A100-SXM4-80GB": "a100-sxm-80gb",
    "NVIDIA H200": "h200-sxm-141gb",
    "NVIDIA B200": "b200-sxm-180gb",
}

_TIERS = (
    ("secureCloud", "securePrice", "on-demand, secure cloud"),
    ("communityCloud", "communityPrice", "on-demand, community cloud"),
)


def parse(payload: dict[str, Any], observed_date: date) -> list[PriceObservation]:
    """Turn a `gpuTypes` response into observations; prices are already USD per GPU-hour."""
    out: list[PriceObservation] = []
    for gpu in payload["data"]["gpuTypes"]:
        slug = GPU_ID_TO_SLUG.get(gpu["id"])
        if slug is None:
            continue
        for available_key, price_key, billing in _TIERS:
            price = gpu.get(price_key)
            if not gpu.get(available_key) or not price or price <= 0:
                continue
            out.append(
                PriceObservation(
                    provider=PROVIDER,
                    gpu_slug=slug,
                    price_usd_per_gpu_hour=Decimal(str(price)),
                    billing=billing,
                    source_url=SOURCE_URL,
                    observed_date=observed_date,
                )
            )
    return out


def fetch(observed_date: date) -> list[PriceObservation]:
    return parse(post_json(API_URL, {"query": QUERY}), observed_date)
