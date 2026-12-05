# Production & Self-Correlation Guardrails

Grounded in *Finding Alphas* (Tulchinsky) and WorldQuant BRAIN portfolio diversity rules.

## 1. Hard Correlation Ceilings
- **Regular & Atom:** `self_correlation < 0.70`, `production_correlation < 0.65` (platform cap `< 0.70`).
- **PowerPool:** `self_correlation < 0.50`, max 3 fields, max 8 operators (no Production Correlation check).

## 2. Anti-Gaming Rule
- **Never** adjust a window, decay, or truncation setting to reduce production or self-correlation.
- If a candidate fails correlation checks, log the crowded dataset/field family in the Experiment Ledger, **stop** tuning that expression, and switch to an orthogonal hypothesis or untouched dataset category in the Pyramid.
