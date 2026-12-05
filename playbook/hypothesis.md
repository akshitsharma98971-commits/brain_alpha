# Hypothesis Design & Alpha Taxonomy

Grounded in *Finding Alphas* (Tulchinsky), *Inside the Black Box* (Narang), *Quantitative Strategies for Achieving Alpha* (Tortoriello), *Hedge Fund Alpha* (Longo), and *Searching for ALPHA* (Warwick).

## 1. Required Hypothesis Structure
Every alpha must begin with a falsifiable economic hypothesis before writing a single FastExpr operator:
1. **Economic Mechanism:** Why does this return spread exist (cash-flow persistence, analyst underreaction, institutional constraints, inventory/working-capital friction, volatility risk premium)?
2. **Counterparty:** Who is on the losing side of the trade (naive GAAP-earnings chasers, benchmark-constrained funds, forced liquidity demanders, retail flow)?
3. **Expected Horizon:** Match signal decay and time-series window to the speed of information diffusion (days for microstructure/sentiment, weeks for analyst revisions, quarters for fundamental/accrual quality).
4. **Expected Sign:** State directional sign (`+` or `-`) upfront. Never flip signs post-hoc unless the original sign reasoning was inverted.
5. **Failure Conditions & Falsification Test:** Define upfront what kills the idea (e.g. "Falsified if IS Sharpe < 0.80, sub-universe Sharpe < 70% of full Sharpe, or single-year PnL > 40%").

## 2. Alpha Strategy Families
- **Fundamental Quality & Accruals** (*Tortoriello*, *Finding Alphas*): Cash conversion, operating accruals vs cash flow, ROIC stability, margin expansion, balance-sheet conservatism.
- **Expectations & Revisions** (*Finding Alphas*): Analyst EPS/revenue revision velocity, forecast dispersion, surprise persistence.
- **Relative Value & Cross-Asset** (*Narang*, *Natenberg*, *Hull*): Implied vs realized volatility spread, option skew, short-interest crowding vs fundamental valuation.
- **Alternative Data & Microstructure** (*Amen & Denev*): News sentiment momentum vs crowding, insider cluster buying, institutional ownership velocity, supply-chain lead-lag.
- **Higher-Moment & Volatility Structure** (*Wilmott*, *Joshi*, *Shreve*): Up/down semivariance asymmetry, return skewness, volatility-of-volatility, illiquidity-adjusted efficiency.

## 3. Rules Against Curve-Fitting
- Never start from an operator template (textbook RSI, MACD, Bollinger, raw close momentum/reversal) and search for data fields to plug in.
- Never sweep windows/decay/truncation to rescue a weak hypothesis (`Sharpe < 1.0`). Stop weak ideas and move to an orthogonal pyramid gap.
