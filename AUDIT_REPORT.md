# Audit Report — BRAIN Alpha Lab

## Executive Summary
An offline reliability, statistical methodology, and architecture audit was performed on `brain-alpha-lab` (`/Users/akshitsharma/Desktop/quant/brain-alpha-lab`). All critical defects identified in evaluation gating, decision normalization, SQLite ledger idempotency, configuration drift, batch HTTP 400 fallback accounting, and offline analytics have been repaired and verified with mocked APIs and temporary SQLite databases (zero live simulations executed; manual-only submission policy preserved).

**Readiness Verdict:** **READY FOR CONTROLLED OFFLINE/DRY-RUN AND SMALL-BATCH RESEARCH RUNS** — subject to keeping `STOP` file controls active and running `brainlab ledger reconcile --dry-run` before mutating any pre-existing production ledger database.

## Critical Defects Found & Verified

| # | Area | Root Cause | Severity | Status |
|---|---|---|---|---|
| 1 | `scripts/wave_runner.py` | Assigned `max_single_year_pnl_share: None` while `validation.py` enforces `SINGLE_YEAR_PNL_SHARE` as a mandatory hard gate (`<= 0.40`). Promotion was unreachable through `wave_runner.py`. | Critical | Fixed via shared `src/brainlab/evaluator.py` + `research._evaluation_data` |
| 2 | `scripts/wave_runner.py` & `src/brainlab/ledger.py` | Decision naming mismatch (`PROMOTE_CANDIDATE` vs `PROMOTE`) caused promoted candidates to be misclassified as rejected in `pyramid_coverage`. | Critical | Fixed via `src/brainlab/decisions.py` (`Decision`, `normalize_decision`) |
| 3 | `src/brainlab/ledger.py` | `record_evaluation` blindly incremented `pyramid_coverage` counters on every call instead of deriving aggregates from trial records. | Critical | Fixed; aggregates rebuild from `simulation_trials` + `reconcile_pyramid_coverage` |
| 4 | `scripts/wave_runner.py` vs `config/thresholds.yaml` | Inconsistent defaults (`daily_cap=1200` vs `400`, `hypothesis_cap=12` vs `6`, `prod_corr=0.50` vs `0.60`, `turnover=0.28` vs `0.30`). | High | Fixed via Pydantic `ThresholdsConfig` & `load_validated_thresholds` |
| 5 | `scripts/wave_runner.py` | Hardcoded `family_trial_count=0`, disabling multiple-testing Sharpe premium (`+0.15` at `>= 10` trials). | High | Fixed via `TrialLedger.count_family_trials` in `evaluator.py` |
| 6 | `src/brainlab/simulator.py` | HTTP 400 `BATCH_FALLBACK` called `simulate()` -> `start_trial()` a second time, double-counting `session_budget` and `daily_cap` and creating duplicate logical trial rows. | Critical | Fixed via `reuse_trial_for_fallback` & `record_http_attempt` |
| 7 | Diagnostics & Analytics | Generic `"ProdCorr=None, live_fails=[]"` strings hid missing-data vs economic vs API failures; no offline analytics command existed. | High | Fixed via `StructuredDiagnosis` & `brainlab analytics report` |

## Unresolved Limitations & Operational Notes
- **Type checker:** Neither `mypy` nor `pyright` is installed in `.venv/bin`; runtime Pydantic validation (`ThresholdsConfig`, `AlphaIdea`, `SimulationSettings`) and `ruff check .` enforce schema and lint invariants.
- **Deflated Sharpe Ratio (DSR):** `research_auditor.deflated_sharpe_ratio_estimate` computes an approximate DSR when `yearly_records` are present (`n_obs = max(len(yearly_records) * 252, 252)`), assuming i.i.d. daily returns and zero skewness / normal kurtosis (`skewness=0.0, kurtosis=3.0`) because full daily return series are not stored in the ledger. Missing return series are never fabricated.
- **Historical SQLite DBs:** Pre-existing `data/trials.sqlite3` files with historical double-counted `pyramid_coverage` rows should be reconciled once using `brainlab ledger reconcile --dry-run` followed by `brainlab ledger reconcile` (which automatically creates a timestamped `.bak` file).
