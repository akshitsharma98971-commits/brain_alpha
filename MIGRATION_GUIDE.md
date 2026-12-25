# Migration Guide & Rollback Instructions

## 1. SQLite Schema Migration (Non-Destructive)
Opening any existing SQLite ledger with `TrialLedger(path)` automatically adds missing columns via `ALTER TABLE` without deleting or overwriting historical rows:
- `simulation_trials`: `baseline_trial_id`, `family_id`, `config_hash`, `config_json`, `completeness`, `diagnostics_json`, `logical_attempts`, `http_attempts`, `platform_accepted`, `manual_submission_status`.
- `hypotheses`: `family_id`, `baseline_trial_id`, `controlled_modification`, `observed_outcome`, `decision_reason`.

## 2. Reconciling Historical `pyramid_coverage` Counts
If your existing `data/trials.sqlite3` was affected by prior `record_evaluation` double-counting or `PROMOTE_CANDIDATE` naming mismatch:
```bash
cd /Users/akshitsharma/Desktop/quant/brain-alpha-lab
.venv/bin/brainlab ledger reconcile --dry-run
.venv/bin/brainlab ledger reconcile
```
- `--dry-run` previews `before` and `after` counts without modifying the database.
- Running without `--dry-run` automatically creates a timestamped `.bak` copy next to `data/trials.sqlite3` before rebuilding `pyramid_coverage` inside a `BEGIN IMMEDIATE` transaction.

## 3. CLI & Configuration Changes
- `scripts/wave_runner.py` now defaults to `config/thresholds.yaml` (`--daily-cap` defaults to `400`, `--prod-max` defaults to `0.60`, hypothesis cap `6`). Stricter flags (e.g. `--prod-max 0.50`) work directly; raising budgets above `config/thresholds.yaml` requires `--allow-budget-override`.
- New offline analytics command:
  ```bash
  .venv/bin/brainlab analytics report --json
  ```

## 4. Safe Rollback Instructions
1. Restore the SQLite database from the automatic `.bak` file if needed:
   ```bash
   cp data/trials.sqlite3.<TIMESTAMP>.bak data/trials.sqlite3
   ```
2. Revert code changes via git (`git checkout -- <files>` or `git revert <commit>`); added SQLite columns are backward-compatible with older `SELECT` queries.
