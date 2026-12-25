# FastExpr Operators, Types & Mathematical Construction

Grounded in WorldQuant BRAIN operator specifications, *Introduction to Linear Algebra* (Wright / Axler), *Convex Optimization* (Boyd & Vandenberghe), and *Advances in Financial Machine Learning* (López de Prado).

## 1. Strict Data-Type Rules
BRAIN data fields have strict types (`MATRIX`, `VECTOR`, `GROUP`, `UNIVERSE`, `SYMBOL`):
- **`VECTOR` fields** (e.g. multi-entry news, text, or factor arrays) **cannot** be passed directly to `rank()`, `zscore()`, `ts_*`, or arithmetic operators. Always reduce first with a vector operator (`vec_avg(x)`, `vec_sum(x)`, `vec_max(x)`, `vec_min(x)`, `vec_stddev(x)`, `vec_ir(x)`, `vec_count(x)`).
- **`MATRIX` fields** must **never** be wrapped in `vec_*` operators.
- **`GROUP` operators** (`group_neutralize`, `group_rank`, `group_zscore`, `group_mean`, `group_median`, `group_scale`, `group_normalize`, `group_backfill`) require a valid group as the group argument (`market`, `sector`, `industry`, `subindustry`, `country`, `exchange`, a `GROUP`-type catalog field, or `bucket(...)` / `densify(...)`).

## 2. Unit Hygiene (Preventing `Incompatible unit` Errors)
- Raw financial fields carry units (currency, shares, days, ratios, percentages).
- Calling `add(a, b)`, `subtract(a, b)`, `a + b`, or `a - b` on fields with different units triggers `Incompatible unit for input ... expected "UNITLESS"`.
- **Rule:** Always transform each leg into a unitless cross-sectional or time-series score (`rank(x)`, `zscore(x)`, `group_rank(x, industry)`, `ts_zscore(x, 63)`, `quantile(x)`, `scale(x)`) **before** adding or subtracting across distinct fields!
- Guard every division denominator with `max(abs(d), eps)` or `add(abs(d), 0.0001)` or use `ts_returns` / yields.

## 3. Orthogonalization & Conditioning (*Linear Algebra* & *Convex Optimization*)
- Use `regression_neut(y, x)` or `vector_neut(y, x)` to orthogonalize a target signal against a known risk/style factor (size, volatility, beta, momentum).
- Prefer smooth cross-sectional conditioning (`rank(x) * rank(y)`, `group_zscore(x, subindustry)`) over hard discontinuous cutoffs unless testing an explicit economic regime gate.
- Keep expressions parsimonious: `<= 4` fields, `<= 8` operators, nesting depth `<= 5`. Simpler topology generalizes better out-of-sample (*Wasserman*, *AFML*).

## 4. Standard Time-Series Windows
- Use trading-week / month / quarter multiples (`5, 10, 21, 42, 63, 126, 252`).
- Never use windows `<= 2` on noisy ratios; never hard-code calendar years (`19xx`/`20xx`).
