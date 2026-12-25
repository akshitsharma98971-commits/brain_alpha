# Overfitting, Multiple Testing & Statistical Validation

Grounded in *Advances in Financial Machine Learning* (López de Prado), *All of Statistics* (Wasserman), *Introduction to Probability* (Blitzstein & Hwang), and *Finding Alphas* (Tulchinsky).

## 1. Multiple-Testing Discipline (Deflated Sharpe Mindset)
- Every simulation tried within a hypothesis family or theme increases false-discovery probability (Bailey & López de Prado, PBO / Deflated Sharpe Ratio).
- Once a research family reaches `multiple_testing_trial_count` (default `10`), add `multiple_testing_sharpe_premium` (`+0.15`) to the required Sharpe gate (`1.58 -> 1.73`).
- Limit per-hypothesis refinements to `max_simulations_per_hypothesis = 3` (baseline + at most 1–2 justified diagnostic steps).

## 2. Regime & Time-Period Stability
- **Single-year PnL share:** No single calendar year may contribute `> 40%` (`max_single_year_pnl_share: 0.40`) of total IS PnL.
- **IS Ladder & Sub-period halves:** Verify both in-sample halves exceed `is_half_sharpe_min = 1.2` and recent 24 months remain consistent.
- Never hard-code dates (`>= 2020`) or add ad-hoc terms to patch a single crisis year.

## 3. Robustness & Transfer Checks
- Check `LOW_SUB_UNIVERSE_SHARPE` (`>= 70%` of full-universe Sharpe).
- Verify transfer across `TOP1000` and `TOP500` (`transfer_sharpe_min >= 1.0`) and plateau stability (`plateau_deviation_max <= 0.15`) before final manual submission.
- **Guardrail:** Unknown or `N/A` platform checks **block promotion**.
