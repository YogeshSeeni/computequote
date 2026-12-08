---
title: "ComputeQuote: Final Project Report"
subtitle: "CS146S, Autumn 2026 · Yogesh Seenichamy · December 10, 2026"
---

**App:** <https://computequote.vercel.app> · **API:** <https://computequote-api.vercel.app/docs> · **Code:** <https://github.com/YogeshSeeni/computequote> · **Board:** <https://github.com/users/YogeshSeeni/projects/2>

# Part A. Business context and requirements

## 1. The problem

Anyone planning an AI training run has to answer "what will this cost?" before a single GPU is rented. The usual answer is one spreadsheet line: 6 × parameters × tokens ÷ peak GPU throughput. That line is wrong in three ways that matter at budgets between $10K and $10M:

- **It ignores memory.** A model that does not fit on the chosen GPU needs tensor, pipeline or data parallelism, and each adds communication time. Feasibility is not in the formula at all.
- **It assumes peak efficiency.** Published runs reach roughly 30 to 45% of peak FLOP/s, so the one-line estimate is low by a factor of two or more.
- **Prices are fragmented.** The same H100 hour costs $2.69 on one provider and $12.29 on another, and price pages go out of date within weeks.

ComputeQuote is a public web tool that replaces the spreadsheet. From a model architecture, a token budget and a GPU type, it finds a parallelism configuration that fits in memory, predicts step time with an analytical performance model, prices the run against GPU rental prices, and shows how its predictions compare with published training runs.

## 2. Target users and context of use

| User | Situation | What they need |
|---|---|---|
| **ML engineer or research lead (primary)** | Scoping a pretraining or fine-tuning run before asking for budget | A feasible config, GPU count, wall-clock time, and the assumptions behind them |
| Founder, finance or operations lead | Budgeting compute, choosing a provider | Defensible dollar figures, a provider comparison, and what moves the number |
| Analyst or community member | Checking a claim such as "model X cost $Y to train" | A fast, transparent estimate and a public accuracy record |

The tool is used at the planning stage, usually by someone who will paste a link to the estimate into a document. That shaped two requirements. Every scenario is encoded in the URL, so a link reproduces the estimate exactly with no account or database. And every number comes with a breakdown, because a planner has to defend it to someone else.

## 3. Requirements

### Functional requirements

| # | Requirement | Status |
|---|---|---|
| F1 | Describe a model (preset or custom), GPU type and count, sequence length, batch and token budget | Done: 11 model presets, 5 GPUs; custom specs through the API only |
| F2 | Per-GPU memory breakdown and a feasible / not-feasible verdict with reasons | Done |
| F3 | Search tensor × pipeline × data parallelism, ZeRO stage and recompute mode; rank by step time | Done |
| F4 | Predict step time, utilization (MFU), GPU-hours and wall-clock time | Done |
| F5 | Price the run per provider, exact to the cent, with source and date; flag stale prices | Done |
| F6 | Collect prices automatically every night | Partly: 2 of 9 providers |
| F7 | Shareable link that reproduces a scenario exactly | Done (URL-encoded) |
| F8 | Public validation page: predicted vs reported GPU-hours for published runs | Done: 11 runs |
| F9 | Inference mode: memory, latency, tokens per second, dollars per million tokens | Done, not validated against measurements |
| F10 | Mixture-of-experts models | Partly: expert parallelism not modeled |
| F11 | Sensitivity analysis: what moves the cost | Done |

### Success metrics

These are the metrics set in the proposal and technical spec in October, with the measured result.

| Metric (as defined in October) | Result in December | Met? |
|---|---|---|
| GPU-hours within ±25% of reported figures for at least 5 published runs | **8 of 11 runs** within ±25% | Yes |
| Cost math exact to the cent | Decimal arithmetic, covered by tests | Yes |
| Feasibility verdicts match published configs | Not demonstrated: the search picks its own fastest config, which often differs from the authors' | No |
| Config search p95 under 1 second | **50 ms** locally over 200 jobs; about 95 ms on the deployed API | Yes |
| At least 8 providers refreshed daily, stale entries flagged | **2 providers** collected nightly; 7 more from a table dated November 5, all flagged stale | No |
| New user to shareable estimate in under 2 minutes | About **20 s** for a practiced user: a keystroke-level-model estimate over 7 pointing actions and 6 keystrokes, plus 1.7 s of measured load and response time. Not timed with real users | Estimated only |
| At least 85% engine test coverage | **99.4%**, gated in CI | Yes |

Two caveats on accuracy. The one efficiency constant was calibrated in November on the Llama 2 and Llama 3.1 runs; the four LLaMA runs added in December were predicted with no constant changed, but they share one GPU type and are not independent of each other. The three misses stay in the table: Llama 3.1 8B and 70B (ratios 0.38 and 0.67; the model card counts every training stage) and DeepSeek-V3 (0.57; expert-parallel communication is not modeled). A full training response takes about 1 second on the deployed API, because the sensitivity panel runs seven more searches.

## 4. How the product works, with examples

**Training estimate.** For a Llama 3 70B pretraining run of 15 trillion tokens on 1,024 H100s, the tool searched 1,608 configurations in 24 ms, found 567 that fit in memory, and recommends tensor parallelism 4 with ZeRO-3. It predicts 4.46M GPU-hours, 181 days and 40% MFU.

**Inference estimate.** Serving the same model on 8 H100s at 2,000 prompt and 500 output tokens per request: two replicas of 4 GPUs, 226 concurrent sequences each, and about $2 per million output tokens at 60% utilization. The page states that this is an upper bound that has not been checked against measured serving benchmarks.

::: {.row}
![Training estimate: verdict, headline numbers and per-GPU memory.](screenshots/final-training.png){width=3.2in}

![Inference estimate: cost per million tokens, throughput, latency, memory.](screenshots/final-inference.png){width=3.2in}
:::

**Prices.** The same GPU-hours are priced on every provider. Rows collected the previous night carry that date; curated rows are marked stale. The cheapest price put this run at $12M when the screenshot was taken and at $10.7M a night later, because the Vast.ai figure is a median over as few as three offers.

**What moves the cost.** The search is re-run with one input changed at a time. Here, FP8 training roughly halves the cost, doubling the cluster halves the time for 2% more money, and the calibrated efficiency constant moves the answer by −13% to +19%. That last row is the honest error bar on the estimate.

::: {.row}
![Cost by provider. RunPod and Vast.ai are collected nightly; the rest are flagged stale.](screenshots/final-prices.png){width=3.2in}

![Sensitivity: one input moved at a time.](screenshots/final-sensitivity.png){width=3.2in}
:::

**Validation.** The accuracy record is public and computed live by the same engine that serves estimates, so it cannot drift from the code.

::: {.crop}
![Validation page: 8 of 11 published runs within ±25%; the three misses stay listed.](screenshots/final-validation.png){width=4.4in}
:::

## 5. Final architecture

![Final architecture: six components and two external price sources.](screenshots/final-architecture.png){.arch width=4.6in}

The product is three layers. A **Next.js web app** holds no state beyond the URL. A **FastAPI service** resolves presets, loads prices and reads the clock. A **pure Python modeling engine** does all the math and performs no I/O: prices and today's date are passed in as arguments. That boundary is the most important design decision in the project. It makes every engine function deterministic and testable by hand arithmetic, and it is enforced by a grep in CI. `docs/MODELING.md` is the engine's specification: it defines every equation and unit in ten sections, and each engine function names the section it implements. No LLM runs in the product.

### Design changes since the proposal

| Proposed in October | Built | Why |
|---|---|---|
| Postgres for price history, saved scenarios and validation results | A JSON file committed nightly by GitHub Actions; scenarios in the URL | Nothing that shipped needed a database, and git keeps the price history |
| API on Fly.io | API on Vercel as a Python function | One platform for both deployments; the API is stateless |
| Collectors for at least 8 providers | Collectors for 2 | Only RunPod and Vast.ai have public price APIs that need no key |
| Short links through `/v1/scenarios` | Long URL with every field | Exact reproduction with no storage |
| AI pull-request review Action | Not built | Units are enforced by naming rules and mypy instead |

Inference mode, mixture-of-experts support, the validation page and sensitivity analysis were stretch goals in the proposal and all shipped, with the limits listed in section 3.

## 6. Agentic readiness

The repository is set up so that an agent can make a correct change without being told the same things twice, and so that a wrong change fails a check instead of reaching a reviewer.

- **`CLAUDE.md`** (38 lines) gives the layout, the commands, and three rules:

  > 1. **No I/O in `engine/`.** CI greps for it.
  > 2. **No silent unit conversions.** Every numeric name carries its unit: `memory_bytes`, `step_time_s`, `price_usd_per_gpu_hour`. Convert only at the edges (API, UI).
  > 3. **Every PR adds a test.** Equation changes add or update a golden or property test.

- **`docs/MODELING.md`** is the contract. Equations are written there first; the agent implements a section and cites it.
- **One command, `make check`**, runs ruff, mypy in strict mode and pytest with an 85% engine coverage gate in about 15 seconds, so an agent can run it after every change. Pre-commit hooks run the same checks.
- **Tests that encode domain truth**: 171 tests, including golden tests against the 11 published runs, Hypothesis property tests for invariants (memory never increases with more parallelism), and hand-computed examples for each equation.
- **CI** repeats `make check`, lints and builds the web app, and runs the no-I/O check below. A second workflow collects prices nightly, and Vercel deploys `main` and previews every pull request.

  ```yaml
  - name: engine does no I/O
    run: |
      ! grep -rnE '^\s*(import|from) (os|sys|io|json|requests|httpx|pathlib|urllib)\b' engine/
  ```

- **`docs/prompts.md`** logs the significant prompts, and `scripts/backlog.sh` creates the 33 GitHub issues, so the board is reproducible.

There are no custom Claude Code hooks or slash commands; the guardrails are the checks above.

# Part B. Reflection on AI use {#part-b}

## Harnesses and models

The primary harness was **Claude Code** in the terminal: Claude Fable 5.1 for the alpha build on November 5 and Claude Fable 5.2 for the final build in the week of December 7. Both sessions started in plan mode, which read the course brief, the proposal and the spec, asked scoping questions, and produced a plan I approved before any code was written. Subagents built three modules in parallel in November, and in December audited the repository and fetched figures from papers.

Chat assistants did their work before any code existed: I used them to choose the project idea and its scope, to draft the October proposal and technical spec, and for background on the domain (parallelism strategies, ZeRO, MFU, GPU pricing and the published training runs). An editor assistant (Cursor or Copilot) was for reading, not writing: asking questions about the codebase and reviewing what Claude Code had produced.

## Which guardrails paid off, and which were overhead

- **Golden tests paid off most.** In November the first efficiency constant predicted 45 to 55% MFU where published runs imply 25 to 43%. The code was clean, typed and consistent, and simply optimistic; nothing else would have caught it.
- **The no-I/O rule.** Live prices, validation, inference and sensitivity were all added as pure functions with data passed in, without changing how the engine is tested.
- **Unit-carrying names with mypy strict.** There was no unit bug in either session.
- **An acceptance pass against the live site.** After merging, 55 scripted API and browser checks found three defects that 164 passing tests and green CI had not: Vercel was building the web app from the wrong directory, an inference error message quoted a memory figure thousands of times too large, and two pages overflowed a phone screen.
- **Overhead:** the coverage gate sits at 85% while coverage is 99.4%, so it has never failed, and the pre-commit hooks arrived on the last day and duplicate CI. The AI review Action, issue templates and a dev container were planned and never built.

## Where agents gave the most leverage, and where I stepped in

The highest leverage was turning a written equation into code, tests and an endpoint in one pass: inference mode went from a spec section to a deployed page with 14 tests in a single sitting. Agents were also good at auditing; one reported that every price row would show as "stale" on demo day, which I had not noticed.

I stepped in on scope and on honesty. I chose what to cut (Postgres, short links, six more collectors), and I decided that misses stay in the validation table instead of being tuned away. Deployment logins, merging and anything touching accounts stayed manual.

## Recurring failures

| Failure | Model or harness limit, or fixable by structure? |
|---|---|
| **Facts recalled from memory.** GPU specs, prices and published GPU-hours in the alpha came from the model's memory | Model limit, fixable by structure: live collectors for two providers, paper figures quoted from the source. Seven providers are still unverified and labelled stale |
| **Optimism.** First-pass constants lean favorable | Model limit, caught by golden tests against published numbers |
| **A subagent's summary was wrong.** The paper-reading agent reported figures as "not found" that were in the text | Harness limit (summaries lose detail). Mitigated by asking for exact quotes and cross-checking totals |
| **Environment slips.** A coverage file committed by a blanket `git add`; a build that broke the running dev server | Fixable by structure: a fuller `.gitignore`, separate build directories |

Over-building was mine as much as the model's: the proposal specified Postgres and short links for a tool that needed neither. I did not observe context rot as wrong output; the spec, the tests and the written plan carried the state through a long session.

## What was not finished, and what is still mocked

- **Not built:** collectors for seven providers, price history, short links, expert-parallel communication for mixture-of-experts models, API break-even for inference, and a custom model editor in the UI.
- **Hand-entered, not live:** the curated prices for seven providers, the GPU datasheet values, and assumed cluster sizes for runs whose papers do not state them (marked "assumed" on the validation page).
- **Not validated:** inference estimates, which are an upper bound, and the usability figure, which is modelled and not measured with users. The nightly price job has been verified by one manual run; its first unattended run had not happened at the time of writing.

## Other trouble

The largest problem was not technical: nothing was committed between the alpha on November 5 and December 7, so the final build happened in the last week. The agent workflow made that recoverable, which is its own lesson about how much these tools compress the build and how little they help with starting.

## Was it rewarding and appropriate?

Yes on both counts. The most rewarding part was calibrating the model against published runs and seeing eight of eleven land within 25%, because it turned a set of equations into something with a public accuracy record. The technical difficulty and time commitment were appropriate for a final project: the scope was large enough to need real cuts and small enough to finish, and the late start was my scheduling, not the scope.
