# Portfolio Construction, Truncation & Weight Hygiene

Grounded in *Convex Optimization* (Boyd & Vandenberghe), *The Concepts and Practice of Mathematical Finance* (Joshi), and *Option Volatility & Pricing* (Natenberg).

## 1. Position Sizing & Concentration Control
- Keep `truncation` within `[0.01, 0.05]` (default `0.02`) so no single stock dominates portfolio variance or fails `CONCENTRATED_WEIGHT`.
- Check `long_count` and `short_count` balance and ensure neither long nor short leg drives `> 70%` (`max_side_pnl_share: 0.70`) of total PnL.
- Monitor liquidity concentration (`max_lowest_decile_book_share <= 0.40` in lowest ADV20 decile).

## 2. Volatility & Derivatives Signals (*Hull*, *Wilmott*, *Natenberg*, *Duffie*, *Shreve*)
- When working with `Option` or `Risk` datasets:
  - Implied vs realized volatility spreads (`IV - RV`), put-call skew changes, and term-structure slopes capture risk-neutral vs physical pricing gaps.
  - Normalize volatility spreads cross-sectionally (`zscore` / `rank`) and neutralize by `INDUSTRY` or `SECTOR` to isolate idiosyncratic information from market-wide beta/vega shocks.
