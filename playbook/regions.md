# Regional Equity Scopes & Liquidity Transfer Rules

## 1. Regional Scope Discipline
- Always specify `region`, `universe`, `delay`, and `neutralization` explicitly in simulation settings.
- Never assume an expression tuned for one region transfers unchanged to another; verify regional coverage (`>= 0.70`), liquidity, and sub-universe retention (`sub_universe_sharpe >= 0.70 * full_sharpe`).

## 2. Liquidity & Sub-Universe Checks
- Prefer liquid universes (e.g., `TOP3000`, `TOP1000`, `TOP500`, `MINVOL10M`) over ultra-thin universes where micro-cap concentration causes `LOW_ROBUST_UNIVERSE_SHARPE` or `CONCENTRATED_WEIGHT` failures.
- Verify transfer across smaller/tighter universes (`TOP1000` / `TOP500`) and ensure single-year PnL concentration stays `<= 40%`.
