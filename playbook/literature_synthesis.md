# Quantitative Research Literature Synthesis

Concise, original operational notes with citations for the BRAIN Alpha Lab research engine.

## 1. Multiple Hypothesis Testing & Backtest Overfitting
- **Bailey & López de Prado (2014), *The Deflated Sharpe Ratio***: Adjusts observed Sharpe for trial count $M$, sample length $T$, skewness, and kurtosis. Requires actual return moments; annual summary rows alone are insufficient for exact DSR (`INSUFFICIENT_DATA`).
- **Bailey, Borwein, López de Prado & Zhu (2017), *The Probability of Backtest Overfitting***: Combinatorially Symmetric Cross-Validation (CSCV) measures the probability that the IS-optimal strategy ranks below the OOS median (`probability_of_backtest_overfitting`).
- **Harvey, Liu & Zhu (2016), *...and the Cross-Section of Expected Returns***: Recommends higher $t$-statistic / Sharpe hurdles as the factor zoo grows (`multiple_testing_trial_count: 10`, `+0.15` Sharpe premium).
- **Benjamini & Hochberg (1995)**: Controls False Discovery Rate (FDR) across families of related hypotheses (`benjamini_hochberg_fdr`).

## 2. Empirical Asset Pricing & Active Portfolio Management
- **Grinold & Kahn, *Active Portfolio Management***: Fundamental Law of Active Management ($\mathrm{IR} \approx \mathrm{IC} \sqrt{\mathrm{BR}}$) and transfer coefficient; emphasizes breadth, orthogonalization, and transaction-cost-aware turnover control.
- **Gu, Kelly & Xiu (2020), *Empirical Asset Pricing via Machine Learning***: Nonlinear interactions and latent factor controls improve out-of-sample predictability only under strict regularization and chronological validation.
- **López de Prado (2018, 2020), *Advances in Financial Machine Learning* & *Machine Learning for Asset Managers***: Purged/embargoed chronological splits, structural break awareness, and rejecting p-hacking / parameter sweeps.

## 3. Econometrics, Time Series & Statistical Learning
- **Campbell, Lo & MacKinlay, *The Econometrics of Financial Markets*** & **Tsay, *Analysis of Financial Time Series***: Non-stationarity, serial correlation, volatility clustering, and microstructure noise (requiring block bootstrap rather than i.i.d. SEs for return Sharpe CIs).
- **James, Witten, Hastie & Tibshirani, *An Introduction to Statistical Learning***: Bias-variance tradeoff, out-of-sample validation, and parsimonious model complexity (`<= 8` operators, `<= 4` fields).
