# Bug Fixes Log — BRAIN Alpha Lab

## Exact Files Added & Modified
- **Added:**
  - `src/brainlab/decisions.py`
  - `src/brainlab/evaluator.py`
  - `src/brainlab/analytics.py`
  - `tests/test_audit_regressions.py`
  - `tests/test_simulator_reliability.py`
  - `tests/test_analytics.py`
- **Modified:**
  - `src/brainlab/config.py`
  - `src/brainlab/ledger.py`
  - `src/brainlab/simulator.py`
  - `src/brainlab/research.py`
  - `src/brainlab/agent_workflow.py`
  - `src/brainlab/cli.py`
  - `scripts/wave_runner.py`

## Fix Details (Before vs After)

### 1. Authoritative Evaluation Service & Yearly PnL Share (`src/brainlab/evaluator.py`, `scripts/wave_runner.py`, `src/brainlab/research.py`, `src/brainlab/agent_workflow.py`)
- **Before:** `scripts/wave_runner.py` set `"max_single_year_pnl_share": None`, while `validation.py` required `SINGLE_YEAR_PNL_SHARE <= 0.40` (`passed=None` failed `all(g.passed is True)`). Missing data was indistinguishable from economic rejection.
- **After:** `evaluate_metrics_offline` and `evaluate_alpha` in `src/brainlab/evaluator.py` (plus `wave_runner.evaluate_wave_candidate_live` reusing `research._evaluation_data`) share one authoritative gate pipeline. Completeness is explicitly classified into `COMPLETE`, `INCOMPLETE_DATA`, and `API_ERROR`. Missing mandatory metrics produce `Decision.INCOMPLETE_DATA` (`is_eligible=False`).

### 2. Typed Decisions & Alias Normalization (`src/brainlab/decisions.py`, `src/brainlab/ledger.py`)
- **Before:** `wave_runner.py` recorded `"PROMOTE_CANDIDATE"`, while `ledger.py` checked `decision == "PROMOTE"`.
- **After:** `Decision`, `EvaluationCompleteness`, and `ManualSubmissionStatus` enums in `src/brainlab/decisions.py` provide a single typed contract. `normalize_decision()` maps historical aliases (`PROMOTE_CANDIDATE`, `PASSING_CANDIDATE`, `VALIDATED`, `SUBMITTABLE_EXCELLENT` -> `Decision.PROMOTE`). Manual submission status (`UNSUBMITTED`) remains strictly separated from promotion/eligibility.

### 3. Ledger Idempotency, Lineage & Reconciliation (`src/brainlab/ledger.py`)
- **Before:** `record_evaluation` incremented `pyramid_coverage` counters on every call; repeated evaluations or rejection-to-promotion transitions corrupted counts.
- **After:** `record_evaluation` runs inside `BEGIN IMMEDIATE` and rebuilds the `(region, delay, dataset_category)` row directly from `simulation_trials` (`status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')`). `reconcile_pyramid_coverage(dry_run=..., backup_dir=...)` creates a timestamped `.bak` copy before rebuilding all rows. Added `family_id`, `baseline_trial_id`, `config_hash`, `config_json`, `completeness`, `diagnostics_json`, `logical_attempts`, `http_attempts`, `platform_accepted`, `manual_submission_status`.

### 4. Unified Validated Configuration (`src/brainlab/config.py`, `scripts/wave_runner.py`)
- **Before:** `wave_runner.py` defaulted to `daily_cap=1200`, `hypothesis_cap=12`, `prod_corr_max=0.50`, and `0.28` screening turnover.
- **After:** `ThresholdsConfig` (Pydantic) and `load_validated_thresholds()` load `config/thresholds.yaml` as authoritative (`daily_simulation_cap=400`, `max_simulations_per_hypothesis=6`, `production_correlation_max=0.60`, `turnover_hard_cap=0.30`), compute deterministic `config_hash`, allow stricter preferences, and reject silent budget/limit relaxation unless `allow_budget_override=True`.

### 5. Batch HTTP 400 Fallback Accounting (`src/brainlab/simulator.py`)
- **Before:** `_run_multi_sim_chunk` marked batch rows `BATCH_FALLBACK` and called `simulate()` again, consuming double budget and creating duplicate logical rows.
- **After:** `_run_multi_sim_chunk` passes `existing_trial_id=tid` on HTTP 400 fallback, calling `ledger.reuse_trial_for_fallback()` and tracking `http_attempts`, `platform_accepted`, and `logical_attempts` separately under `BEGIN IMMEDIATE` reservations.
