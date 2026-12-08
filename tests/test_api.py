import pytest
from fastapi.testclient import TestClient

from api.main import app
from engine.validation import PUBLISHED_RUNS, TOLERANCE

client = TestClient(app)

SCENARIO = {
    "model": "llama-3-70b",
    "gpu": "h100-sxm-80gb",
    "n_gpus": 1024,
    "seq_len": 8192,
    "global_batch_tokens": 8 * 2**20,
    "total_tokens": 15 * 10**12,
}


def test_healthz() -> None:
    assert client.get("/healthz").json() == {"status": "ok"}


def test_presets() -> None:
    body = client.get("/v1/presets").json()
    assert {m["slug"] for m in body["models"]} >= {"llama-3-70b", "llama-2-7b"}
    assert any(g["slug"] == "h100-sxm-80gb" for g in body["gpus"])
    assert body["models"][0]["spec"]["n_params"] > 0


def test_prices_filter_and_staleness_fields() -> None:
    body = client.get("/v1/prices", params={"gpu": "a100-sxm-80gb"}).json()
    assert body["observations"]
    assert all(o["gpu_slug"] == "a100-sxm-80gb" for o in body["observations"])
    assert {"is_stale", "price_usd_per_gpu_hour", "source_url"} <= set(body["observations"][0])


def test_estimate_train_happy_path() -> None:
    r = client.post("/v1/estimate/train", json=SCENARIO)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["best"]["feasible"] is True
    assert body["best"]["perf"]["step_time_s"] > 0
    assert body["cost"]["gpu_hours"] > 0
    assert body["cost"]["by_provider"]
    assert body["cost"]["min_cost_usd"] == body["cost"]["by_provider"][0]["cost_usd"]
    assert body["job"]["n_params"] > 70e9
    assert "model=llama-3-70b" in body["scenario_query"]
    assert "batch_m=8.388608" in body["scenario_query"]  # exact, so reload keeps divisibility
    assert body["search_time_ms"] < 1000
    assert len(body["alternatives"]) <= 4
    assert {c["lever"] for c in body["sensitivity"]} == {
        "gpus",
        "batch",
        "precision",
        "efficiency",
        "price",
    }


def test_estimate_train_custom_model_spec() -> None:
    custom = dict(SCENARIO)
    custom["model"] = {
        "name": "custom 1B",
        "n_layers": 16,
        "d_model": 2048,
        "n_heads": 16,
        "n_kv_heads": 4,
        "d_ff": 8192,
        "vocab_size": 32000,
    }
    custom["n_gpus"] = 8
    r = client.post("/v1/estimate/train", json=custom)
    assert r.status_code == 200, r.text
    assert r.json()["job"]["model_slug"] is None


def test_unknown_preset_is_404() -> None:
    assert client.post("/v1/estimate/train", json={**SCENARIO, "model": "nope"}).status_code == 404
    assert client.post("/v1/estimate/train", json={**SCENARIO, "gpu": "nope"}).status_code == 404


def test_bad_batch_is_422() -> None:
    r = client.post("/v1/estimate/train", json={**SCENARIO, "global_batch_tokens": 8193})
    assert r.status_code == 422


def test_configs_search() -> None:
    r = client.post("/v1/configs/search", json={**SCENARIO, "top_k": 3})
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 < len(body["feasible"]) <= 3
    assert all(c["reason"] for c in body["infeasible"])


def test_validation_lists_every_published_run() -> None:
    body = client.get("/v1/validation").json()
    assert body["n_runs"] == len(PUBLISHED_RUNS) == len(body["runs"])
    assert body["tolerance"] == TOLERANCE
    assert body["n_within_tolerance"] == sum(r["within_tolerance"] for r in body["runs"])
    for row in body["runs"]:
        assert row["within_tolerance"] == (abs(row["ratio"] - 1) <= TOLERANCE)
        predicted = row["ratio"] * row["reported_gpu_hours"]
        assert row["predicted_gpu_hours"] == pytest.approx(predicted)
        assert row["source_url"].startswith("https://")
        par = row["parallel"]
        assert par["tp"] * par["pp"] * par["dp"] == row["n_gpus"]


INFER = {
    "model": "llama-3-70b",
    "gpu": "h100-sxm-80gb",
    "n_gpus": 8,
    "prompt_tokens": 2000,
    "output_tokens": 500,
}


def test_estimate_infer_happy_path() -> None:
    r = client.post("/v1/estimate/infer", json=INFER)
    assert r.status_code == 200, r.text
    body = r.json()
    best = body["best"]
    assert best["feasible"] is True and best["tp"] in (2, 4, 8)
    assert best["n_replicas"] == 8 // best["tp"]
    assert body["configs"][0] == best
    assert any(not c["feasible"] and c["reason"] for c in body["configs"])  # tp=1 cannot hold it
    rows = body["cost"]["by_provider"]
    assert (
        rows
        and body["cost"]["min_usd_per_million_output_tokens"]
        == (rows[0]["usd_per_million_output_tokens"])
    )
    assert all(
        float(x["usd_per_million_total_tokens"]) < float(x["usd_per_million_output_tokens"])
        for x in rows
    )


def test_estimate_infer_nothing_fits_returns_reasons_and_no_cost() -> None:
    r = client.post("/v1/estimate/infer", json={**INFER, "model": "llama-3.1-405b"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["best"] is None and body["cost"] is None
    assert all(c["reason"] for c in body["configs"])


def test_estimate_infer_errors() -> None:
    assert client.post("/v1/estimate/infer", json={**INFER, "model": "nope"}).status_code == 404
    assert client.post("/v1/estimate/infer", json={**INFER, "gpu": "nope"}).status_code == 404
    bad = {**INFER, "gpu": "a100-sxm-80gb", "precision": "fp8"}
    assert client.post("/v1/estimate/infer", json=bad).status_code == 422
    assert client.post("/v1/estimate/infer", json={**INFER, "utilization": 0}).status_code == 422
