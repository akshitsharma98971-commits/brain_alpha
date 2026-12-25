---
name: brain-alpha-harness
description: >-
  Runbook for the single-layer Antigravity WorldQuant BRAIN research harness in
  brain-alpha-lab. Use when starting a research session, inspecting pyramid gaps,
  authoring candidate waves, validating FastExpr expressions, running BRAIN
  multi-simulations, checking Alpha IDs, or recovering interrupted trials.
---

# BRAIN Alpha Harness (Single-Layer Antigravity Workflow)

All commands run from `/Users/akshitsharma/Desktop/quant/brain-alpha-lab` via `.venv/bin/brainlab`.

## 1. Session Preflight
1. Verify BRAIN authentication (never print `.env` or `.session/cookies.json`):
   ```bash
   .venv/bin/brainlab auth
   ```
2. Check ledger status and recover any interrupted `IN_PROGRESS` trials:
   ```bash
   .venv/bin/brainlab status --limit 15
   .venv/bin/brainlab recover
   ```
3. Inspect ranked Pyramid Gaps for the target region (`USA`, `EUR`, `CHN`, `ASI`, `GLB`, `IND`, etc.):
   ```bash
   .venv/bin/brainlab pyramid --region USA
   ```
   If switching to a new region or universe without local metadata, sync first:
   ```bash
   .venv/bin/brainlab catalog sync --region USA --universe TOP3000
   ```

## 2. Pull Live Context
Export pyramid gaps, high-coverage (`>= 70%`) catalog fields, operators, recent trials, and the strict JSON candidate schema:
```bash
.venv/bin/brainlab agent context --region USA --limit 40 --output queue/agent_brief.json
```
Add `--category <Category>` or `--theme "<theme>"` to focus on a specific dataset category.

## 3. Author Candidate Waves
Read `queue/agent_brief.json`, [thresholds.yaml](../../../config/thresholds.yaml), and relevant guides in `playbook/` (`hypothesis.md`, `operators.md`, `data_hygiene.md`, `neutralization.md`, `costs.md`, `overfitting.md`, `prod_corr.md`).

Write a JSON array of candidate objects (matching `candidate_schema` in `queue/agent_brief.json`) to `queue/<wave_name>.json` (`queue/` is gitignored). Ensure:
- Every candidate states a falsifiable economic hypothesis, counterparty, horizon, expected sign, failure conditions, falsification test, and `why_not_a_clone`.
- Only field IDs present in `data/catalog.sqlite3` with coverage `>= 0.70` and not already overused in recent trials.
- Strict FastExpr hygiene: `VECTOR` fields reduced via `vec_*`, unitless inputs (`rank`/`zscore`/`group_rank`/`ts_zscore`) before `add`/`subtract`, guarded denominators, windows in `{5, 10, 21, 42, 63, 126, 252}`, `<= 8` operators, `<= 4` fields (`<= 3` preferred), nesting `<= 5`.
- Conservative settings: `pasteurization: "ON"`, `unitHandling: "VERIFY"`, `nanHandling: "ON"`, `decay <= 5`, `truncation` in `[0.01, 0.05]` (default `0.02`).

## 4. Static Pre-Screen (Mandatory Before Simulation)
```bash
.venv/bin/brainlab agent validate queue/<wave_name>.json
```
Fix every reported error or warning before simulating.

## 5. Simulate & Evaluate (Multi-Sim)
Run a dry-run first if needed, then execute via BRAIN multi-simulation (default batch size `10`, concurrency `6`):
```bash
.venv/bin/brainlab agent simulate queue/<wave_name>.json --multi-sim --batch-size 10 --concurrency 6
```
Append `--push-github` only when the user wants sanitized `ledger/` and `reports/runs/` snapshots pushed to GitHub.

## 6. Inspect, Check Live Alphas, & Iterate
- Inspect live Alpha IDs (platform checks, ProdCorr, SelfCorr, threshold pass/fail):
  ```bash
  .venv/bin/brainlab agent check <ALPHA_ID_1> <ALPHA_ID_2>
  ```
- Review outputs in `reports/candidates/` (gitignored), `reports/runs/`, and `ledger/`.
- When refining a viable candidate (`iteration > 1` with `hypothesis_id` / `parent_trial_id`), change at most **one** justified setting or structural fix targeting the observed failure mode (max `6` sims per hypothesis).
- Kill weak ideas (`Sharpe < 1.0`) or `ProdCorr >= 0.60` candidates cleanly and rotate to the next Pyramid Gap. Never add or invoke any `/submit` endpoint.
