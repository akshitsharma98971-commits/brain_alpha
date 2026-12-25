# Production Correlation & Anti-Gaming Discipline

## 1. Hard Ceilings (`config/thresholds.yaml`)
- **Regular / Atom:** `self_correlation < 0.60` and `production_correlation < 0.60` (hard audit ceiling `< 0.65`).
- **PowerPool:** `self_correlation < 0.50` (no production correlation check).
- **No Gaming Rule:** Never tweak lookback windows, decay, or truncation to lower `production_correlation`. If an idea hits a correlation ceiling, stop (`STOP_CORR`) and pivot to an orthogonal economic hypothesis.

## 2. Structural Orthogonalization Principles
1. **Avoid unscaled cap/price value multiples alone:** Simple valuation ratios scaled only by market cap tend to be heavily crowded.
2. **Use explicit orthogonalization:** Pair primary fundamental/estimate signals with `vector_neut(...)` or `regression_neut(...)` against a broad risk/liquidity/momentum control vector.
3. **Separate factor families:** Combining two signals from the same factor family (e.g., two price-reversal legs) inflates correlation without adding independent alpha.
4. **Audit `ACTIVE` portfolio overlap:** Before authoring a new wave, run `brainlab audit --refresh` to avoid anchoring on already-saturated fields in your own portfolio.
