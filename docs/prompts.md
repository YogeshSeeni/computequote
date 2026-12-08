# Prompt log

Significant prompts to coding agents and how the result changed. Newest first.

## 2026-12-07 — final build (Claude Code, plan mode)
- **Prompt:** "Need to complete my final project" with the three course briefs
  pasted in. Two read-only subagents audited the repo (docs and tooling;
  implemented vs stubbed). Finding that changed the plan: every price row would
  show "stale" on demo day because the table was dated 2026-11-05.
- **Scoping answers:** maximum feature push, deploy both services, report as a
  Google Doc. Approved plan had a feature freeze and an explicit cut list
  (Postgres, short links, share cards, interleaved pipeline).
- **Ground rule set in the plan:** calibration is not tuned to hit the accuracy
  target; misses stay in the table. Result: four LLaMA runs added with no
  constant changed, all within ±25% (8 of 11 overall); DeepSeek-V3 added and
  recorded as a miss at 0.57.
- **Fact-checking brief to a web-fetch subagent:** "answer each item with the
  exact sentence or table row quoted ... say 'not found' rather than guessing."
  Its first summary marked several figures as not found; the quoted pass
  corrected them (LLaMA Table 15 GPU-hours, DeepSeek-V3 Table 1).
- **Order of work for each feature:** MODELING.md section, engine function,
  hand-computed test, API route, page. Inference (§8), MoE (§9) and sensitivity
  (§10) each followed it.
- **Caught by verification, not by the agent's first attempt:** a screenshot
  check that captured a different app on port 3000; a coverage file committed by
  `git add -A`; a build that broke the running dev server.

## 2026-11-05 — alpha build (Claude Code, plan mode)
- **Prompt:** "Let's work on the alpha release task." Agent read the assignment
  brief, proposal and technical spec PDFs, confirmed no code existed, and asked
  four scoping questions (stack for tonight, backlog tool, write-up format, repo).
- **Result:** Approved plan: engine + FastAPI + minimal Next.js page, GitHub
  Issues/Projects backlog, Markdown→PDF write-up, public repo.
- **Constraint added mid-plan:** no Claude attribution anywhere in the project.
- **Subagent briefs (same evening):** three parallel agents, each given CLAUDE.md,
  the MODELING.md sections to implement, exact function signatures, a TDD
  requirement and a four-command done criterion (ruff format, ruff check, mypy,
  pytest on their two files). Memory agent returned 54 tests, performance agent
  19 tests, web agent a lint-clean Next.js 15 build verified over CDP against
  the real API. Both engine agents flagged the lead's deliberate spec change
  (uneven pipeline stages) instead of silently adapting.
- **Calibration prompt:** "sweep MATMUL_EFFICIENCY over 0.45–0.70 against
  validate_all()". Result: 0.55 chosen (4/6 runs within ±25%), two xfails with
  reasons, MODELING.md §6/§7 updated.
