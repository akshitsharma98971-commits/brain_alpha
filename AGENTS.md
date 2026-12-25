---
description: Workspace rules for WorldQuant BRAIN Alpha Lab (single-layer Antigravity harness, safety, and FastExpr discipline).
---

# BRAIN Alpha Lab — Workspace Rules

## Environment & CLI Execution
- Always run commands from the repository root using `.venv/bin/brainlab` and `.venv/bin/python` (do not assume `brainlab` is on global `PATH`).
- After any Python or config edit, verify with `.venv/bin/python -m pytest -q` and `.venv/bin/ruff check src tests scripts`.

## Manual-Only Safety & Privacy Guardrails
- **Never** add, call, or suggest any `/submit` endpoint (`tests/test_safety_guard.py` enforces this). All passing candidates remain `UNSUBMITTED` drafts for human review.
- **Never** print, echo, or commit `.env`, `.session/`, `data/*.sqlite3`, or credential/cookie strings.
- **Never** submit simulations before passing `.venv/bin/brainlab agent validate <file>` (or static `validate_idea`) and checking `.venv/bin/brainlab agent memory-brief --topic ... --family-id ...` for prior family outcomes.
- Honor the `STOP` file convention (`touch STOP` halts new simulations cleanly).

## Quantitative & FastExpr Rules (`config/thresholds.yaml` is source of truth)
- Start every alpha from a falsifiable economic hypothesis (`hypothesis`, `inefficiency`, `counterparty`, `horizon`, `expected_sign`, `failure_conditions`, `falsification_test`, `why_not_a_clone`) grounded in `playbook/*.md`.
- Use **only** verified catalog field IDs, data types (`MATRIX`, `VECTOR`, `GROUP`), and operators from `brainlab agent context` / `data/catalog.sqlite3` with field coverage `>= 0.70`.
- **Type & unit safety:**
  - Always reduce `VECTOR` fields (`vec_avg`, `vec_sum`, etc.) before `rank`, `ts_*`, or arithmetic; never apply `vec_*` to `MATRIX` fields.
  - Transform raw fields into unitless scores (`rank`, `zscore`, `group_rank`, `ts_zscore`, `quantile`, `scale`) before `add`, `subtract`, `+`, or `-`.
  - Guard all denominators with `max(abs(d), 0.0001)` or `abs(d)`.
  - Pass valid group args (`market`, `sector`, `industry`, `subindustry`, `country`, `exchange`, or a `GROUP` catalog field) to `group_*` operators.
- **Windows & complexity:**
  - Use standard trading windows (multiples of `5` or `21`, always `> 2`); never hard-code calendar years.
  - Respect limits: `<= 8` operators, `<= 4` fields (`<= 3` preferred; `<= 3` required for PowerPool), nesting depth `<= 5`.
- **Anti-overfitting, Originality & Statistical Rigor:**
  - Follow `playbook/research_auditor_chn.md`, `playbook/chn_literature_corpus.md`, and `playbook/literature_synthesis.md`.
  - Distinguish economic decision (`PROMOTE`, `REFINE`, `STOP_CORR`, `STOP_WEAK`, `STOP_ERROR`, `INCOMPLETE_DATA`), evaluation completeness (`COMPLETE`, `INCOMPLETE_DATA`, `API_ERROR`), infrastructure status (`OK`, `RATE_LIMIT`, `TIMEOUT`, `AUTHENTICATION_FAILURE`, `API_ERROR`), and eligibility (`ELIGIBLE`/`INELIGIBLE`). Missing correlation data never conceals an already observed performance failure.
  - Explicit `family_id` with zero trials returns `0` (no fallback to unrelated `dataset_category` trials).
  - Never fabricate statistical observations (exact DSR, block-bootstrap CI, PBO) from annual summaries alone; return `INSUFFICIENT_DATA` unless real daily returns or subperiod panels are present.
  - Gates (`config/thresholds.yaml`): Regular/Atom `Sharpe >= 1.58`, `Fitness >= 1.0`, `self_correlation < 0.60`, `production_correlation < 0.60` (hard ceiling `< 0.65`), `turnover` in `[0.01, 0.30)` (`< 0.25` target), `decay <= 5`, `margin >= 5.0 bps`, `sub_universe_sharpe >= 0.70 * full_sharpe`, `max_single_year_pnl_share <= 0.40`.
  - Never sweep windows, decay, or truncation to lower `production_correlation` or rescue weak hypotheses (`Sharpe < 1.0`). Change at most one justified diagnostic lever per refinement (`max_simulations_per_hypothesis: 6`), and rotate pyramid gaps after `4` consecutive kills.
