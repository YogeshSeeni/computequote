# Demo script: what to do by hand (5 to 8 minutes)

Expo: Thursday December 10, 7:00 to 10:00 PM, CoDa B60. Stay until the teaching team has graded you.

Slides: `docs/slides/slides.pdf` (11 slides; rebuild with `make slides`).

## What they grade, and where it is

| They look for | Slides | Time |
|---|---|---|
| 1. Context and requirements brief | 1 to 3 | 1.5 min |
| 2. Working demo | 4, then the browser | 3 min |
| 3. AI use: tools and environment setup | 5 to 6 | 1 min |
| 4. Reflection: metrics, AI most/least effective, changes and roadmap | 7 to 11 | 2 min |

## Before you present

1. Open `docs/slides/slides.pdf` and go full screen (Preview: View > Enter Full Screen, or Slideshow).
2. Open three browser tabs, in this order:
   - Training: <https://computequote.vercel.app/?model=llama-3-70b&gpu=h100-sxm-80gb&n_gpus=1024&tokens_t=15&seq_len=8192&batch_m=8.388608&precision=bf16&zero=auto&recompute=auto>
   - Inference: <https://computequote.vercel.app/inference?model=llama-3-70b&gpu=h100-sxm-80gb&n_gpus=8&prompt_tokens=2000&output_tokens=500&precision=bf16&batch_seqs=&utilization_pct=60>
   - Validation: <https://computequote.vercel.app/validation>
3. In the Training tab press **Estimate** once, so the API is warm.
4. Read the **Cheapest cost** tile and remember tonight's number (about $12M). Prices change nightly; GPU-hours, days and MFU do not.
5. If the venue network is down, run it locally (port 3000 is taken by another app on this laptop):

   ```bash
   COMPUTEQUOTE_CORS_ORIGINS=http://localhost:3001 uv run uvicorn api.main:app --port 8000
   cd web && PORT=3001 pnpm dev        # then open http://localhost:3001 and paste the query string
   ```

## During: slide by slide

Press the right arrow to advance. "(reveal)" means one extra press shows more on the same slide.

**Slide 1, title.** Say: the usual spreadsheet line says this Llama 3 70B run needs 1.8M GPU-hours; a real run needs about 4.5M. ComputeQuote predicts the real number before you rent a GPU.

**Slide 2, the problem (2 reveals).** One press per box: it ignores memory; it assumes peak efficiency; prices are fragmented.

**Slide 3, the solution.** Say who it is for (an ML engineer scoping a run before asking for budget) and trace the pipeline left to right. Mention the two requirements: every estimate is a link, every number has a breakdown.

**Slide 4, live demo.** Say "let me show it", then switch to the browser (Cmd+Tab):

1. **Training tab.** Point at the green **Feasible** verdict and the chosen config (TP 4, ZeRO 3).
2. Point at the tiles: **4.46M GPU-hours, 181 days, 40% MFU**, and tonight's cost.
3. Point at the memory bar: activations dominate.
4. Click the **GPUs** field, type `8`, press **Estimate**. The verdict turns red with the reason. Type `1024` and press **Estimate** again.
5. Scroll to **Cost by provider**. Say: RunPod and Vast.ai are from last night's collector; the others are flagged stale on purpose.
6. Scroll to **What moves the cost**. Say: FP8 halves it; doubling the cluster halves the time for 2% more money; the efficiency rows are the error bar.
7. Scroll up, click **Copy share link**, open a new tab, paste, Enter. Same estimate, no account. Close that tab.
8. **Inference tab.** Say: two 4-GPU replicas, about $2 per million output tokens. Say plainly: this mode is not validated against measurements.
9. **Validation tab.** Say: 8 of 11 published runs within 25%; point at the three red misses.
10. Switch back to the slides (Cmd+Tab) and press the right arrow.

**Slide 5, AI tools.** Claude Code built it (plan mode first, subagents for parallel modules). Chat assistants for the idea, proposal and spec. Cursor or Copilot for reading code. No LLM runs in the product.

**Slide 6, environment.** The spec comes first, the agent implements it, and the gates reject a wrong change. Read the three rules.

**Slide 7, accuracy (1 reveal).** Target was 5 runs, result is 8 of 11. Press once to show why the three misses miss, and say you kept them in the table.

**Slide 8, all targets.** Four met, two missed, one only modelled. Say the misses out loud: 2 of 8 providers live; feasibility never compared with published configs; usability is an estimate, not a user test.

**Slide 9, AI most and least effective (1 reveal).** Best at equation to code and tests in one pass. Worst at facts from memory and optimism. Press once: how you adapted.

**Slide 10, what changed.** Postgres and Fly.io dropped; 2 collectors, not 8; stretch goals that shipped.

**Slide 11, what is next (3 reveals).** One press per roadmap item. End on the URL and take questions.

## If you run long

Cut demo steps 7 and 8 first, then slide 10.

## For attendees who walk up (60 seconds)

Show slide 1, then the Training tab: change GPUs to 8, press Estimate, change it back. Then the Validation tab.

## Likely questions

- **Why did three runs miss?** The Llama 3.1 model card counts every training stage; DeepSeek-V3 needs expert-parallel communication, which is not modeled. I did not tune the constant to hide them.
- **Why only two live providers?** Only RunPod and Vast.ai have public price APIs that need no key. The other seven are a dated table, flagged stale.
- **Did you test with users?** No. The 20-second figure is a keystroke-level estimate plus measured load time.
- **Why no database?** Nothing that shipped needed one. Prices are a JSON file committed nightly, and a scenario lives in its URL.
- **How do you know the code is right?** Golden tests against published runs, property tests, and hand-computed examples; 171 tests, 99.4% engine coverage.

## After

Upload the report PDF (`docs/final-report.pdf`) to Gradescope by 11:59 PM tonight.
