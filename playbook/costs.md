# Transaction Costs, Turnover, Decay & Margin

Grounded in *Algorithmic Trading* (Chan), *Inside the Black Box* (Narang), and *Finding Alphas* (Tulchinsky).

## 1. Turnover & Margin Discipline
- **Turnover floor:** `>= 0.01` (avoid static/degenerate portfolios that barely rebalance).
- **Turnover target:** `< 0.25` (green); **hard cap:** `< 0.30`.
- **Margin gate:** `>= 5 bps` minimum (`> 4-5 bps` floor; `>= 8 bps` green). Low-margin alphas do not survive realistic slippage and borrow costs.

## 2. Diagnostic Levers (Not Parameter Sweeps)
- If `turnover >= 0.30` on an otherwise valid signal (`Sharpe >= 1.2`, correct sign):
  - Prefer a single justified smoothing step: increase `decay` (`1 -> 3` or `3 -> 5`, up to `decay_max=5`), OR wrap a noisy daily component in `ts_mean(x, 5)` / `hump(x, hump=0.01)`.
  - If turnover remains `>= 0.30` after one smoothing adjustment, the signal is too noisy for D1 equity execution — **stop the idea**.
- Never inflate `decay` past `5` (or `10` for explicit themed exceptions) just to pass turnover if the underlying signal horizon is short.
