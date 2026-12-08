"""API price loading: collected file merged over the curated table, CORS from env."""

import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import prices as api_prices
from api.main import LOCAL_ORIGINS, allowed_origins, app
from engine.prices import CURATED_PRICES

client = TestClient(app)


@pytest.fixture
def prices_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    path = tmp_path / "prices.json"
    monkeypatch.setenv("COMPUTEQUOTE_PRICES_PATH", str(path))
    monkeypatch.delenv("COMPUTEQUOTE_PRICES_URL", raising=False)
    api_prices.reset_cache()
    yield path
    api_prices.reset_cache()


def _write(path: Path, observed: date) -> None:
    body = {
        "collected_at": f"{observed.isoformat()}T06:00:00+00:00",
        "observations": [
            {
                "provider": "RunPod",
                "gpu_slug": "h100-sxm-80gb",
                "price_usd_per_gpu_hour": "4.39",
                "billing": "on-demand, secure cloud",
                "source_url": "https://www.runpod.io/pricing",
                "observed_date": observed.isoformat(),
            }
        ],
    }
    path.write_text(json.dumps(body))


def test_collected_observation_is_fresh_and_replaces_curated_row(prices_file: Path) -> None:
    _write(prices_file, date.today())
    rows = client.get("/v1/prices", params={"gpu": "h100-sxm-80gb"}).json()["observations"]
    runpod_rows = [r for r in rows if r["provider"] == "RunPod"]
    assert [(r["price_usd_per_gpu_hour"], r["is_stale"]) for r in runpod_rows] == [("4.39", False)]
    assert any(r["provider"] == "Lambda" for r in rows)  # curated providers remain


def test_missing_file_falls_back_to_curated_table(prices_file: Path) -> None:
    assert not prices_file.exists()
    assert api_prices.current_prices() == CURATED_PRICES


def test_estimate_uses_collected_prices(prices_file: Path) -> None:
    _write(prices_file, date.today())
    scenario = {
        "model": "llama-3-70b",
        "gpu": "h100-sxm-80gb",
        "n_gpus": 1024,
        "global_batch_tokens": 8 * 2**20,
        "total_tokens": 15 * 10**12,
    }
    by_provider = client.post("/v1/estimate/train", json=scenario).json()["cost"]["by_provider"]
    (runpod_row,) = [r for r in by_provider if r["provider"] == "RunPod"]
    assert runpod_row["price_usd_per_gpu_hour"] == "4.39" and runpod_row["is_stale"] is False


def test_unreachable_url_falls_back_to_file(
    prices_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(prices_file, date.today())
    monkeypatch.setenv("COMPUTEQUOTE_PRICES_URL", "http://127.0.0.1:9/prices.json")
    api_prices.reset_cache()
    assert any(o.billing == "on-demand, secure cloud" for o in api_prices.current_prices())


def test_allowed_origins_parses_env() -> None:
    assert allowed_origins(None) == LOCAL_ORIGINS
    assert allowed_origins(" https://a.example/ , https://b.example ,") == [
        *LOCAL_ORIGINS,
        "https://a.example",
        "https://b.example",
    ]
