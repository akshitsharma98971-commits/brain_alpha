# Research Methodology & Quantitative Diagnostics

## 1. Authoritative Gate Enforcement (`config/thresholds.yaml`)
All evaluation paths (`research.py`, `scripts/wave_runner.py`, `agent_workflow.py`, `evaluator.py`) enforce the same mandatory hard gates:
- **Regular / Atom:** `Sharpe >= 1.58` (plus multiple-testing premium), `Fitness >= 1.0`, `self_correlation < 0.60`, `production_correlation < 0.60` (audit ceiling `< 0.65`), `turnover` in `[0.01, 0.30)` (`< 0.25` target), `margin >= 5.0 bps`, `sub_universe_sharpe` pass, `IS_LADDER_SHARPE` pass, `CONCENTRATED_WEIGHT` pass, and `max_single_year_pnl_share <= 0.40`.
- **Completeness Gate:** Missing any mandatory metric classifies the evaluation as `EvaluationCompleteness.INCOMPLETE_DATA` (`Decision.INCOMPLETE_DATA`, `is_eligible=False`). Missing metrics are never defaulted to `0` or treated as passing.

## 2. Multiple-Testing Protection & DSR
- `TrialLedger.count_family_trials(family_id=..., dataset_category=..., region=...)` counts distinct logical trials across sessions (`status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')`).
- When `family_trial_count >= 10` (`multiple_testing_trial_count`), the required Sharpe threshold increases by `+0.15` (`multiple_testing_sharpe_premium`).
- **Limitation of Simple Sharpe Premium:** A step-function `+0.15` threshold adjustment does not account for return-series correlation among tested strategies, non-normal skewness/kurtosis, or exact effective independent trials.
- **Optional DSR Diagnostic:** When real `yearly_records` are returned by BRAIN, `evaluator.py` computes `deflated_sharpe_ratio_estimate(sharpe, n_trials=max(family_trial_count, 1), n_obs=max(len(yearly_records) * 252, 252))` using `src/brainlab/research_auditor.py`. Full daily PnL series are not fabricated when absent.

## 3. Structured Quantitative Diagnostics (`StructuredDiagnosis`)
Generic strings (`ProdCorr=None, live_fails=[]`) are replaced with `StructuredDiagnosis`:
- `primary_failure_code` & `secondary_failure_codes`
- `observed_metrics` & `required_thresholds`
- `missing_metrics` & `skipped_checks`
- `api_error` & `completeness`
- `hypothesis_id`, `parent_trial_id`, `iteration`
- `family_trial_count`, `deflated_sharpe_ratio`
- `recommended_action` (grounded in `diagnostics.diagnose_trial`, enforcing `STOP_CORR` without parameter sweeping when correlation ceilings fail)

## 4. Offline Research Analytics (`brainlab analytics report`)
`src/brainlab/analytics.py` reports 20 metrics with exact denominators:
- `correlation_failure_rate_among_checked` uses `correlation_checks_completed` (non-null `production_correlation`) as its denominator — missing `production_correlation` is never treated as `0`, and unrequested checks are never counted as passing.
- `missing_data_rate` and `incomplete_and_failed_api_evaluations` separate infrastructure/data gaps from economic rejections.
