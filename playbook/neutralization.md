# Neutralization & Risk Factor Control

Grounded in *Inside the Black Box* (Narang), *Convex Optimization* (Boyd & Vandenberghe), and *Linear Algebra* (Wright / Axler).

## 1. Matching Neutralization to Economic Scope
- **`SUBINDUSTRY` / `INDUSTRY`:** Default for fundamental, margin, accrual, inventory, and analyst signals where accounting ratios and capital intensity differ structurally across industries.
- **`SECTOR`:** Suitable when cross-industry relative allocation within a sector carries signal (e.g. macro sensitivity or supply-chain pairs).
- **`MARKET`:** Only when cross-sector timing is an explicit part of the hypothesis; expect higher risk of factor/style tilt concentration.

## 2. Diagnostic Rule (Change One Setting at a Time)
- Never sweep all 4 neutralization modes blindly.
- If a baseline signal fails `LOW_SUB_UNIVERSE_SHARPE` or `CONCENTRATED_WEIGHT`, step up neutralization granularity once (e.g. `SECTOR -> INDUSTRY -> SUBINDUSTRY`) or apply explicit `group_neutralize(expr, subindustry)` / `regression_neut(expr, size_proxy)` with an economic justification.
