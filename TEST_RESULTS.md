# Test Results — Offline Repair & Verification

## Verification Environment
- Working directory: `/Users/akshitsharma/Desktop/quant/brain-alpha-lab`
- Python: `.venv/bin/python` (Python 3.11.17, pytest 8.4.2)
- Linter: `.venv/bin/ruff check .`
- Live simulations executed: **0** (all HTTP/API interactions mocked; temporary SQLite databases used via `tmp_path`).

## Commands & Observed Output
```text
.venv/bin/python -m pytest -q
........................................................................ [ 67%]
..................................                                       [100%]
106 passed
```

```text
.venv/bin/ruff check .
All checks passed!
```

```text
ls .venv/bin/mypy .venv/bin/pyright
no mypy/pyright installed
```

## Regression & Reliability Coverage Added
- **`tests/test_audit_regressions.py`:**
  - `test_repro_ledger_record_evaluation_idempotency_and_transition`
  - `test_repro_missing_yearly_share_blocks_hard_gate`
  - `test_repro_batch_fallback_budget_double_counting`
  - `test_wave_runner_promotes_fully_populated_passing_candidate`
  - `test_missing_yearly_statistics_remains_incomplete_and_ineligible`
  - `test_promoted_candidate_increments_passed_and_rejection_to_promotion_updates`
  - `test_reconcile_pyramid_coverage_backup_and_dry_run`
  - `test_same_input_produces_same_decision_across_entry_points`
  - `test_multiple_testing_penalty_boundary_below_at_above` (tested at `9`, `10`, `11` family trials)
  - `test_api_error_distinguishable_from_weak_hypothesis`
  - `test_every_mandatory_hard_gate_is_enforced` (parametrized across 9 mandatory gates)
  - `test_config_defaults_and_budget_override_guard`
- **`tests/test_simulator_reliability.py`:**
  - HTTP 400 batch fallback budget/trial reuse, HTTP 429 `Retry-After`, HTTP 500, `requests.Timeout`, missing `Location` header, partial batch completion, `STOP` file halt, interrupted session `pending_trials`, and 8-thread concurrent `start_trial` budget enforcement.
- **`tests/test_analytics.py`:**
  - `generate_analytics_report` exact denominators (missing `production_correlation` excluded from checked denominator, never treated as `0`) and `brainlab analytics report --json` CLI verification.
