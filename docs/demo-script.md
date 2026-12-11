# Demo script (5 to 8 minutes)

Expo: Thursday December 10, 7:00 to 10:00 PM, CoDa B60. Room opens 6:30.

**Slides:** <https://claude.ai/artifact/WDxgXr7y9hYvs4RzQGzmVq> (8 slides; slides 1–3 before the demo, slide 4 is the demo holding slide, 5–8 after).

**Before you start:** open the three tabs below and run one estimate, so the API is warm.
Dollar figures move with the nightly prices; GPU-hours, days and MFU do not.

**If the venue network fails**, run the app locally. Port 3000 is used by another app on this
laptop, so use 3001 (tested on December 7):

```bash
COMPUTEQUOTE_CORS_ORIGINS=http://localhost:3001 uv run uvicorn api.main:app --port 8000
cd web && PORT=3001 pnpm dev        # then open http://localhost:3001
```

The share URLs below work with either host.

1. Training: <https://computequote.vercel.app/?model=llama-3-70b&gpu=h100-sxm-80gb&n_gpus=1024&tokens_t=15&seq_len=8192&batch_m=8.388608&precision=bf16&zero=auto&recompute=auto>
2. Inference: <https://computequote.vercel.app/inference?model=llama-3-70b&gpu=h100-sxm-80gb&n_gpus=8&prompt_tokens=2000&output_tokens=500&precision=bf16&batch_seqs=&utilization_pct=60>
3. Validation: <https://computequote.vercel.app/validation>

## 1. Context and requirements (1 min)
- Who: an ML engineer or research lead scoping a training run before asking for budget.
- Problem: the usual estimate is one line, 6 × params × tokens ÷ peak throughput. It ignores
  whether the model fits in memory, assumes 100% efficiency (real runs get 30 to 45%), and
  prices vary 4× between providers.
- ComputeQuote: architecture, token budget and GPU in; feasible config, time, GPU-hours and
  dollars out, with a public accuracy record.

## 2. Working demo (3 min)
- **Training tab.** Llama 3 70B, 15T tokens, 1,024 H100s. Point at: the green verdict and the
  chosen config; 4.46M GPU-hours, 181 days, roughly $11M to $12M; the memory bar (activations dominate).
- Change GPUs to 8 and press Estimate: the verdict turns red with the reason. Change it back.
- **Cost by provider:** RunPod and Vast.ai rows are from last night's collector; the others are
  flagged stale on purpose.
- **What moves the cost:** FP8 halves it; doubling the cluster halves the time for 2% more money;
  the efficiency rows are the error bar.
- **Copy share link**, paste it in a new tab: the same estimate, no account.
- **Inference tab.** Same model on 8 H100s: two 4-GPU replicas, about $2 per million output
  tokens, decode bound by memory bandwidth. Say plainly that this mode is not validated.
- **Validation tab.** 8 of 11 published runs within ±25%. Point at the three misses and why
  they are still listed.

## 3. AI use and environment (1 to 2 min)
- Claude Code, plan mode first, subagents for independent modules.
- The setup: `MODELING.md` is the contract (equations before code); `CLAUDE.md` has three rules
  (no I/O in the engine, units in every name, every PR adds a test); `make check` runs lint,
  strict types, 171 tests and a coverage gate in about 15 seconds; CI greps the engine for I/O.
- No LLM runs in the product.

## 4. Reflection and learnings (1 to 2 min)
- **Against the October metrics:** accuracy met (8 of 11, target 5); search p95 50 ms (target
  1 s); coverage 99.4% (target 85%); cost exact to the cent. **Missed:** live prices for 2
  providers, not 8; feasibility was not compared with published configs; the under-2-minute usability figure is a modelled 20 s, not a user test.
- **AI most effective:** equation to code, tests and endpoint in one pass. **Least effective:**
  facts from memory (prices, GPU-hours) and optimism; golden tests against published numbers
  were what caught it.
- **What changed:** Postgres and Fly.io dropped for a committed JSON file and one platform.
- **Roadmap:** collectors for the other seven providers, expert-parallel communication for MoE,
  validating inference against measured benchmarks, interleaved pipelines.
