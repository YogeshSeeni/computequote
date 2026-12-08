# ComputeQuote

Open cost modeling for AI training and inference. Give it a model
architecture, a token budget and a GPU type; it finds a parallelism config that
fits in memory, predicts step time with a roofline + communication model, and
prices the run against GPU rental prices collected nightly.

- **App:** https://computequote.vercel.app
- **API:** https://computequote-api.vercel.app/docs

CS146S, Stanford, Autumn 2026. Final report: `docs/final-report.md`.

## What it does
- **Training** (`/`): feasible parallelism config (TP × PP × DP, ZeRO stage,
  recompute), per-GPU memory breakdown, step time, MFU, GPU-hours, cost by
  provider, and a sensitivity panel showing what moves the cost.
- **Inference** (`/inference`): replica size, concurrent sequences, time to
  first token, tokens per second and dollars per million tokens.
- **Validation** (`/validation`): predicted vs reported GPU-hours for 11
  published runs, computed live. 8 are within ±25%; the misses stay listed.
- **Prices**: RunPod and Vast.ai are collected nightly into `data/prices.json`;
  other providers come from a curated table and are flagged stale after 14 days.

## Run locally
```bash
uv sync --all-groups && make api        # FastAPI on http://localhost:8000 (/docs)
cd web && pnpm install && pnpm dev      # UI on http://localhost:3000
make check                              # ruff + mypy + pytest (85% engine coverage gate)
uv run python -m collectors.run         # refresh data/prices.json
```

## Docs
- `docs/MODELING.md` — every equation, unit and invariant.
- `docs/final-report.md` — business context, requirements and AI-use reflection.
- `docs/prompts.md` — log of significant prompts to coding agents.
- `docs/proposal.pdf`, `docs/technical-spec.pdf`, `docs/alpha-release.md` — earlier project documents.
