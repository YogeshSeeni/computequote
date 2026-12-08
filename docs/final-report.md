---
title: "ComputeQuote: Final Project Report"
subtitle: "CS146S, Autumn 2026 · Yogesh Seenichamy · December 10, 2026"
---

**App:** <https://computequote.vercel.app> · **API:** <https://computequote-api.vercel.app/docs> · **Code:** <https://github.com/YogeshSeeni/computequote> · **Board:** <https://github.com/users/YogeshSeeni/projects/2>

# Part A. Business context and requirements

## 1. The problem

Anyone planning an AI training run has to answer "what will this cost?" before a single GPU is rented, and the usual answer is a spreadsheet with one line in it: 6 × parameters × tokens ÷ peak GPU throughput. That line is wrong in three ways that matter at budgets between $10K and $10M:

- **It ignores memory.** A model that does not fit on the chosen GPU needs tensor, pipeline or data parallelism, and each adds communication time. Whether a run is feasible at all is not in the formula.
- **It assumes peak efficiency.** Published runs achieve roughly 30 to 45% of peak FLOP/s, not 100%, so the one-line estimate is low by a factor of two or more.
- **Prices are fragmented.** The same H100 hour costs $2.69 on one provider and $12.29 on another, and price pages go out of date within weeks.

ComputeQuote is a public web tool that replaces the spreadsheet. From a model architecture, a token budget and a GPU type, it finds a parallelism configuration that fits in memory, predicts step time with an analytical performance model, prices the run against GPU rental prices, and shows how its predictions compare with published training runs.

## 2. Target users and context of use

| User | Situation | What they need from the tool |
|---|---|---|
| **ML engineer or research lead (primary)** | Scoping a pretraining or fine-tuning run before asking for budget | A feasible parallelism config, GPU count, wall-clock time, and the assumptions behind them |
| Founder, finance or operations lead | Writing the compute line of a budget, choosing a provider, negotiating a contract | Defensible dollar figures, a provider comparison, and what moves the number |
| Analyst or community member | Checking a claim such as "model X cost $Y to train" | A fast, transparent estimate and a public accuracy record |

The tool is used at the planning stage: before the run, in a meeting or a document, usually by someone who will paste a link to the estimate. That shaped two requirements. Every scenario is encoded in the URL, so a link reproduces the estimate exactly with no account or database. And every number is explained by a breakdown, because a planner has to defend it to someone else.

## 3. Requirements

### Functional requirements

| # | Requirement | Status |
|---|---|---|
| F1 | Describe a model (preset or custom spec), GPU type, GPU count, sequence length, batch and token budget | Done. 11 model presets, 5 GPUs; custom specs through the API only |
| F2 | Per-GPU memory breakdown and a feasible / not-feasible verdict with reasons | Done |
| F3 | Search tensor × pipeline × data parallelism, ZeRO stage and recompute mode; rank feasible configs by step time | Done |
| F4 | Predict step time, utilization (MFU), GPU-hours and wall-clock time | Done |
| F5 | Price the run per provider, exact to the cent, with source and observation date; flag stale prices | Done |
| F6 | Collect prices automatically every night | Partly. 2 of 9 providers (RunPod, Vast.ai) |
| F7 | Shareable link that reproduces a scenario exactly | Done (URL-encoded) |
| F8 | Public validation page: predicted vs reported GPU-hours for published runs | Done. 11 runs |
| F9 | Inference mode: memory, latency, tokens per second, dollars per million tokens | Done, not validated against measurements |
| F10 | Mixture-of-experts models | Partly. Parameters, memory and FLOPs; expert parallelism not modeled |
| F11 | Sensitivity analysis: what moves the cost | Done |

### Non-functional requirements and success metrics

These are the success metrics set in the proposal and technical spec at the start of the quarter, with the measured result.

| Metric (as defined in October) | Result in December | Met? |
|---|---|---|
| GPU-hours within ±25% of reported figures for at least 5 published runs | **8 of 11 runs** within ±25% (`GET /v1/validation`) | Yes |
| Cost math exact to the cent | Decimal arithmetic, half-up rounding, covered by tests | Yes |
| Feasibility verdicts match published configs | Not demonstrated. The search picks its own fastest config, which often differs from what the authors ran | No |
| Config search p95 under 1 second | p95 of **50 ms** over 200 jobs (every preset × GPU × 4 cluster sizes) locally; about 95 ms per search on the deployed API. The full training response takes about 1 s there, because the sensitivity panel runs seven more searches | Yes |
| At least 8 providers refreshed daily, stale entries flagged | **2 providers** collected nightly by a scheduled job that commits to the repository; 7 more from a curated table dated November 5, all flagged stale | No |
| New user to shareable estimate in under 2 minutes | *[To fill in: time one or two people from the landing page to a copied link, or state it was not tested.]* | Not yet tested |
| At least 85% engine test coverage | **99.4%**, enforced as a gate in `make check` and CI | Yes |

Two caveats on the accuracy result. The single efficiency constant was calibrated in November on the Llama 2 and Llama 3.1 runs; the four LLaMA runs added in December were predicted with no constant changed, so they are an out-of-sample check, but all share one GPU type and are not independent of each other. And the three misses are kept in the table: Llama 3.1 8B and 70B (ratios 0.38 and 0.67, where the model card counts every training stage) and DeepSeek-V3 (0.57, where expert-parallel communication is not modeled).

## 4. How the product works, with examples

**Training estimate.** The example below is a Llama 3 70B pretraining run of 15 trillion tokens on 1,024 H100s. The tool searched 1,608 configurations in 24 ms, found 567 that fit in memory, and recommends tensor parallelism 4 with ZeRO-3. It predicts 4.46M GPU-hours, 181 days of wall-clock time, 40% MFU, and a cost of $12M at the cheapest price observed when the screenshot was taken.

![Training estimate: verdict, six headline numbers and the per-GPU memory breakdown.](screenshots/final-training.png){width=6.3in}

**Prices.** The same GPU-hours are priced on every provider. Rows collected the previous night carry that date; rows from the curated table are marked stale so the reader knows which numbers to re-check. The dollar figures move with the nightly prices while the GPU-hours do not: the next night's Vast.ai figure, a median over only three offers, was a third lower and took the same run to $10.7M.

![Cost by provider. RunPod and Vast.ai rows are collected nightly; the rest are flagged stale.](screenshots/final-prices.png){width=5.2in}

**What moves the cost.** The search is re-run with one input changed at a time. For this scenario, FP8 training roughly halves the cost, doubling the cluster halves the time for 2% more money, and the one calibrated efficiency constant moves the answer by −13% to +19%. That last row is the honest error bar on the whole estimate.

![Sensitivity panel: one input moved at a time.](screenshots/final-sensitivity.png){width=5.2in}

**Inference estimate.** Serving the same model on 8 H100s at 2,000 prompt and 500 output tokens per request: two replicas of 4 GPUs, 226 concurrent sequences each, decode limited by memory bandwidth rather than compute, and about $2 per million output tokens at 60% utilization ($2.06 in the screenshot, $1.84 a day later). The page states that this is a roofline upper bound that has not been checked against measured serving benchmarks.

![Inference estimate: cost per million tokens, throughput, latency and memory.](screenshots/final-inference.png){width=6.3in}

**Validation.** The accuracy record is public and computed live by the same engine that serves estimates, so it cannot drift from the code.

![Validation page: 8 of 11 published runs within ±25%; the three misses stay listed.](screenshots/final-validation.png){width=6.3in}

## 5. Final architecture

![Final architecture: six components and two external price sources.](screenshots/final-architecture.png){width=6.5in}

The product is three layers. A **Next.js web app** holds no state beyond the URL. A **FastAPI service** resolves presets, loads prices and reads the clock. A **pure Python modeling engine** does all the math and performs no I/O of any kind: prices and today's date are passed in as arguments. That boundary is the most important design decision in the project. It makes every engine function a deterministic function that can be tested by hand arithmetic, lets calibration be a five-line loop, and is enforced by a grep in CI. No LLM runs in the product.

`docs/MODELING.md` is the specification for the engine. It defines every equation, unit and invariant in ten sections, and each engine function names the section it implements.

### Design changes since the proposal

| Proposed in October | Built | Why |
|---|---|---|
| Postgres (Neon) for price history, saved scenarios and validation results | A JSON file committed nightly by GitHub Actions; scenarios in the URL; validation computed on request | No feature that shipped needed a database. Git gives price history for free. Price-history API and saved scenarios were cut with it |
| API on Fly.io | API on Vercel as a Python function | One platform and one login for both deployments; the API is stateless, so it did not need a long-running server |
| Collectors for at least 8 providers | Collectors for 2 | Only RunPod and Vast.ai expose public price APIs that need no key. The rest need scraping and were not built |
| Short links through `/v1/scenarios` | Long URL with every field | Reproduces scenarios exactly with no storage |
| AI pull-request review Action with a unit-consistency checklist | Not built | Units are enforced by naming rules and mypy instead |

Inference mode, mixture-of-experts support, the validation page and sensitivity analysis were stretch goals in the proposal and all shipped, with the limits listed in section 3.

## 6. Agentic readiness: how the codebase is set up for coding agents

The repository was organized so that an agent can make a correct change without being told the same things twice, and so that a wrong change fails a check instead of reaching a reviewer.

- **`CLAUDE.md`** (38 lines) gives the layout, the commands, and three rules:

  > 1. **No I/O in `engine/`.** CI greps for it.
  > 2. **No silent unit conversions.** Every numeric name carries its unit: `memory_bytes`, `step_time_s`, `peak_flops_per_s`, `price_usd_per_gpu_hour`. Convert only at the edges (API, UI) and name the converted value.
  > 3. **Every PR adds a test.** Equation changes add or update a golden or property test.

- **`docs/MODELING.md`** is the contract. Equations are written and reviewed there first; the agent implements a section and cites it. When a number looks wrong, the fix is a sentence in the spec plus a test.
- **One command, `make check`**, runs ruff, mypy in strict mode and pytest with an 85% engine coverage gate. It takes about 15 seconds, so an agent can run it after every change.
- **Tests that encode domain truth**: 165 tests, including golden tests against the 11 published runs, Hypothesis property tests for invariants (memory never increases with more parallelism; time components sum to the step time), and hand-computed examples for each new equation.
- **CI** (GitHub Actions) repeats `make check`, runs the no-I/O grep on `engine/`, and lints and builds the web app. A second workflow collects prices nightly. Vercel builds a preview of the API and the web app for every pull request and deploys `main` to production.

  ```yaml
  - name: engine does no I/O
    run: |
      ! grep -rnE '^\s*(import|from) (os|sys|io|json|requests|httpx|pathlib|sqlalchemy|urllib)\b' engine/
  ```

- **Pre-commit hooks** run the same lint, type and no-I/O checks locally.
- **`docs/prompts.md`** logs the significant prompts and what each produced.
- **Backlog as code**: `scripts/backlog.sh` creates the 33 GitHub issues with priority, area and milestone, so the board is reproducible.

There are no custom Claude Code hooks or slash commands in the repository; the guardrails are the checks above.

# Part B. Reflection on AI use

## Harnesses and models

The primary harness was **Claude Code** in the terminal: Claude Fable 5.1 for the alpha build on November 5 and Claude Fable 5.2 for the final build in the week of December 7. Both sessions started in plan mode, which read the course brief, the proposal and the spec, asked scoping questions, and produced a plan I approved before any code was written. The alpha session used three parallel subagents for the memory model, the performance model and the web page; the final session used read-only subagents to audit the repository and to fetch figures from papers.

*[To fill in: how you used Cursor or Copilot, and which chat assistants you used for the proposal, spec or research, with one concrete example of each.]*

## Which guardrails paid off, and which were overhead

**Paid off most:**

- **The golden tests.** In November the first efficiency constant predicted 45 to 55% MFU where published runs imply 25 to 43%. Nothing else would have caught that: the code was clean, typed and internally consistent, and simply optimistic. In December the same tests turned the DeepSeek-V3 run into a recorded miss instead of a quiet one.
- **The no-I/O rule for the engine.** Live prices, the validation endpoint, inference mode and sensitivity analysis were all added without touching how the engine is tested, because each is a pure function with data passed in.
- **Unit-carrying names with mypy strict.** There was no unit bug in either session. mypy also caught a real mistake in a new test (dividing a value that could be `None`).
- **`MODELING.md` before code.** Each December feature began as a new section, which made the hand-checked tests straightforward to write.
- **Looking at the screenshot.** A browser check of the new pages returned console errors and a screenshot of a different application that happened to be running on the same port. Reading the image, not the exit code, caught it.
- **An acceptance pass against the live site.** After merging, 55 scripted API and browser checks found three defects that 164 passing tests and green CI had not: Vercel was building the web app from the wrong directory, so pushes to `main` would not have updated the site; an inference error message quoted a memory figure thousands of times too large; and two pages overflowed a phone screen. All three were fixed.

**Overhead, or did not work as intended:**

- **The coverage gate** sits at 85% while coverage is 99.4%, so it has never failed. It also made running a single test file report failure, which is noise.
- **Pre-commit hooks** arrived on the last day and duplicate CI; they have prevented nothing yet.
- **The harness's permission checks** blocked merging a pull request automatically. That is the guardrail doing its job, but the nightly price workflow could not run until I approved the merge.
- **Planned and never built:** the AI pull-request review Action, issue templates and a dev container.

## Where agents gave the most leverage, and where I stepped in

The highest leverage was turning a written equation into code, tests and an endpoint in one pass. Inference mode went from a spec section to a deployed page with 14 tests in a single sitting, and three modules were built in parallel in about 40 minutes in November. Agents were also good at the audit: one read every file and reported that every price row would show as "stale" on demo day, which I had not noticed.

I stepped in on scope and on honesty. I chose what to cut (Postgres, short links, six more collectors), and I decided that misses stay in the validation table instead of being tuned away. Deployment logins, merging and anything touching accounts stayed manual.

## Recurring failures

| Failure | Limit of the model or harness, or fixable by structure? |
|---|---|
| **Facts recalled from memory.** GPU specs, provider prices and published GPU-hours in the alpha came from the model's memory | Model limit, fixable by structure. In December two providers were replaced by live collectors and paper figures were fetched and quoted from the source. Seven providers are still unverified, and are labelled stale |
| **Optimism.** First-pass constants and estimates lean favorable | Model limit, caught by a verification loop (golden tests against published numbers) |
| **A subagent's summary was wrong, then corrected itself.** The paper-reading agent first reported several figures as "not found" that were in the text | Harness limit (summaries lose detail). Mitigated by asking for exact quotes and by cross-checking: the DeepSeek-V3 layer shapes were only accepted because they reproduce the paper's 671B total and 37B active parameters |
| **Environment slips.** A generated coverage file was committed by a blanket `git add`; a production build run beside the dev server broke it; a first deployment failed and passed on retry without a diagnosed cause | Fixable by structure: a fuller `.gitignore`, separate build directories, deploy logs kept |
| **Over-building.** The proposal specified Postgres, short links and a paid price API for a tool that needed none of them | Mine as much as the model's. Fixed by cutting scope against the success metrics |
| **Context rot** | Not observed as wrong output. The December session was long enough to be summarized by the harness mid-way; the spec, the tests and the written plan carried the state |

## What was not finished, and what is still mocked

- **Not built:** collectors for seven providers, price history, Postgres, short links, share-card images, the interleaved pipeline schedule, expert-parallel communication for MoE, API break-even for inference, the custom model editor in the UI, the AI review Action.
- **Still hand-entered, not live:** the curated price table for seven providers (dated November 5 and flagged stale), the GPU datasheet values, and the assumed cluster sizes for runs whose papers do not state them (marked "assumed" on the validation page).
- **Not validated:** inference estimates. The model is an upper bound with a calibration constant borrowed from training.
- **Verified once, by hand:** the nightly price workflow was triggered manually on `main`, collected 12 observations and committed them, and the deployed API served them. Its first unattended scheduled run had not happened at the time of writing.
- **Noisy by construction:** the Vast.ai price is a median over as few as three marketplace offers, and moved by a third between two collections half an hour apart.

## Other trouble

The largest problem was not technical: nothing was committed between the alpha on November 5 and December 7, so the final build happened in the last week. The agent workflow made that recoverable, which is its own lesson about how much these tools compress the build and how little they help with starting.

## Was it rewarding and appropriate?

*[To fill in, in your own words: whether the project was rewarding, and whether the technical difficulty and time commitment were appropriate.]*
