# Data Hygiene, Stationarity & Alternative Data

Grounded in *The Book of Alternative Data* (Amen & Denev) and *Advances in Financial Machine Learning* (López de Prado).

## 1. Coverage & Sparsity
- Require `coverage >= 0.70` (`catalog.min_field_coverage`) for core equity universes (`TOP3000`, `TOP1000`).
- Sparse event/fundamental/alternative fields (earnings revisions, insider transactions, short interest, news sentiment) often have missing days between updates.
- Inspect update frequency and consider `ts_backfill(x, k)` or `days_from_last_change(x)` only when economically meaningful (e.g. staleness decay of analyst estimates or quarterly fundamentals), not to manufacture artificial persistence.

## 2. Stationarity & Leakage Prevention (*AFML*)
- Raw price or balance-sheet levels are non-stationary. Prefer scale-invariant ratios, margins, yields, cross-sectional ranks (`rank`, `group_rank`), or changes (`ts_delta(x, 21)`, `ts_zscore(x, 63)`).
- Always respect `delay=1` point-in-time availability. Never mix future/adjusted fields or construct features that implicitly leak forward-looking corporate actions.
- Verify `pasteurization: "ON"` and `unitHandling: "VERIFY"` in all simulation settings.

## 3. Alternative Data Hygiene (*Amen & Denev*)
- Alternative datasets (news, social media, option skew, institutional holdings, supply chain) often contain extreme outliers and universe-selection bias.
- Always apply `winsorize(x, std=4)` or `rank()`/`quantile()` before linear combination, and validate performance on `TOP1000` / `TOP500` sub-universes to ensure the signal isn't driven by illiquid microcaps.
