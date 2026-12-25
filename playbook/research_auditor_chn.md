# China (CHN) Quantitative Research Auditor & Factor-Zoo Discipline

See also [chn_literature_corpus.md](chn_literature_corpus.md) for the indexed 100-source corpus (60 CHN papers, 25 general quant papers, 15 books) and `src/brainlab/research_auditor.py` for automated enforcement.

## 1. Core Principle: Dataset Diversity != Information Diversity
- **Never** assume `different dataset = different information`. Multiple BRAIN datasets (`mdl175`, `mdl39`, `model170`, `other561`, `pv27`, `model14`, `ai_equity_alpha`) often load on the same underlying **Factor Zoo** exposures: **Momentum, Reversal, Value, Quality, Liquidity, Volatility**.
- Classify every hypothesis by its **underlying economic mechanism** and **factor family** *before* simulating using `brainlab.research_auditor.classify_factor_families()`.

## 2. Four-Property Evaluation (Never Sharpe Alone)
Every `CHN` hypothesis must be evaluated on:
1. **Predictive value**: Does it explain future cross-sectional returns in `TOP2000U`?
2. **Incremental value**: Does the residual $\epsilon$ in $X = \sum_i \beta_i F_i + \epsilon$ add information beyond existing production factors (`ProdCorr < 0.60`, target `< 0.50`)?
3. **Robustness**: Does it survive `LOW_ROBUST_UNIVERSE_SHARPE`, `IS_LADDER_SHARPE`, sub-universe checks, and different neutralization/grouping regimes?
4. **Economic validity**: Is there a defensible A-share economic/microstructure mechanism (`T+1`, price limits, short-sale constraints, retail attention, PEAD)?

## 3. Mathematical Consistency & Sign-Flip Audit
- In a frictionless symmetric simulation, $S(-R) = -S(R)$.
- **Whenever a sign flip produces asymmetric Sharpe** (e.g., `-5.74` vs `+0.89`), **stop and audit before interpreting**:
  1. Was the *entire* expression negated (`reverse(vector_neut(X, Y))`) or only an inner component (`vector_neut(reverse(X), Y)`)?
  2. Were simulation settings (`neutralization`, `truncation`, `decay`, `maxTrade`, `nanHandling`) identical?
  3. Did `NaN`s, `pasteurization`, or long/short constraints alter the effective universe?
  4. Did turnover / transaction costs differ?
- **Verified Empirical Audit (`n = 123` matched exact `CHN TOP2000U` `(X, -X)` pairs on `2026-12-20..21`, see `reports/runs/chn_sign_flip_audit_2026_12_21.md`):**
  - Verified operator definitions in `data/catalog_chn.sqlite3`: `reverse(x) = -x`, `vector_neut(x, y)` computes the linear orthogonal residual (so `vector_neut(-x, y) = -vector_neut(x, y)` mathematically).
  - Across **123** matched `(X, reverse(X))` pairs (`123/123` asymmetric with `|S(X)+S(-X)| >= 0.50`) with identical `settings_json` and nearly identical turnover (`ΔTO ≈ 0.001–0.002`), the average net return drag $C = -(R(+X) + R(-X))/2$ fits:
    $$C(\text{TO}) = 0.0338 + 0.1991 \cdot \text{TO} \qquad (R^2 = 0.8993)$$
    - Slope / 252 trading days $\approx 7.90\text{ bps}$ per unit daily turnover (`STATISTICAL`, `n=73`: `C = 0.0316 + 0.2082 * TO`, `R^2 = 0.9180`, mean drag Sharpe `1.75`; `CROWDING`, `n=50`: `C = 0.0366 + 0.1905 * TO`, `R^2 = 0.9009`, mean drag Sharpe `1.05`).
  - **Consequence for `CHN` research:** Never blindly flip a negative `CHN` trial expecting `S_flip ≈ -S_orig`. Under `STATISTICAL`/`CROWDING`, a symmetric fixed + turnover drag ($S_{\text{drag}} \approx 1.05\text{–}1.75$ mean, up to `~2.45` at high TO) shifts **both** signs downward: $\widehat{S}_{\text{flip}} \approx -S_{\text{orig}} - 2 S_{\text{drag}}(\text{neut}, \text{TO})$. *Caveat:* BRAIN's proprietary cost/borrow kernel source is unobservable, so the exact split between short-borrow cost, stamp duty/commission, and execution slippage remains an empirical inference rather than an inspected kernel constant.

## 4. Batch Research-Audit Report Standard
For every `CHN` research batch, produce a structured report (`render_batch_audit_markdown`) containing:
1. **Research hypothesis**
2. **Economic mechanism**
3. **Underlying factor family**
4. **Potential redundancy**
5. **Statistical evidence** (including DSR multiple-testing check via `deflated_sharpe_ratio_estimate`)
6. **Confounding variables**
7. **Data limitations**
8. **Robustness findings**
9. **Alternative explanations**
10. **Final research assessment** — classify unsupported hypotheses as **unsupported** rather than sweeping parameters against the same historical period.

## 5. Priority Literature Anchors
- *Taming the Factor Zoo* (Feng, Giglio & Xiu) & *Taming the Factor Zoo in China's Equity Market: A Bayesian Approach*
- *Shrinking the Cross-Section* (Kozak, Nagel & Santosh) & *Factor Models for Chinese A-Shares*
- *Finding Anomalies in China* (454 univariate strategies) & *Replicating Anomalies* (Hou, Xue & Zhang)
- *The Probability of Backtest Overfitting* & *The Deflated Sharpe Ratio* (Bailey et al.)
- *Empirical Asset Pricing via Machine Learning* (Gu, Kelly & Xiu), *Does Academic Research Destroy Stock Return Predictability?* (McLean & Pontiff), *Open Source Cross-Sectional Asset Pricing* (Chen & Zimmermann)
