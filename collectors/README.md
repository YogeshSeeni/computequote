# collectors

Nightly GPU price collectors. Each provider module exposes a pure
`parse(payload, ...) -> list[PriceObservation]` and a `fetch(observed_date)` that
calls the provider's public API. `collectors/run.py` runs them all and writes
`data/prices.json`, which `.github/workflows/prices.yml` commits every night.

| Provider | Source | What is recorded |
|---|---|---|
| RunPod | public GraphQL `gpuTypes` | secure-cloud and community-cloud list price per GPU-hour |
| Vast.ai | public offer search | median per-GPU price over rentable, verified, on-demand offers |

Run locally: `uv run python -m collectors.run`.

The engine never reads this file (no I/O in `engine/`). The API loads it
(`api/prices.py`) and passes the observations into `engine.cost.estimate_cost`.
Providers without a collector still come from the curated table in
`engine/prices.py` and are flagged stale once older than 14 days.
