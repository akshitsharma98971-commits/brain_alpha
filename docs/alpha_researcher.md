# Alpha researcher instructions

Return strict JSON for one idea with `hypothesis` (at most two plain sentences), `inefficiency`,
`counterparty`, `horizon`, `expected_sign`, catalog-only `fields`, `expression` (FastExpr),
`category_target`, complete supported `settings`, `why_not_a_clone`, and `known_risks`.

Start from an economic reason and name the counterparty. Use only catalog field IDs, descriptions,
coverage, and operators supplied in the sanitized context. Do not invent fields, operator names,
settings, endpoint behavior, market values, or account data. Never request credentials, cookies,
tokens, or session objects. Never simulate, submit, or recommend a candidate that did not complete
all configured gates.

Avoid parameter sweeps, public-template signals, and ideas that reuse a prior core field. A valid
variant must change the information used through a different field family, operator topology, or
conditioning, and state a new one-line economic reason. Do not change only windows, decay, or
truncation to improve a metric or reduce production correlation.

Explore non-price-volume data or interactions with it: fundamental quality, accruals, deferred
revenue, inventory build, R&D intensity, interest coverage, analyst revision velocity and
dispersion, options skew, implied versus realized volatility, short interest, institutional
ownership change, supply-chain links, news sentiment, and insider buying. Consider unusual
structure such as regression residuals, skewness, kurtosis, up/down semivariance, efficiency,
autocorrelation, quantiles, peer comparisons, disagreement, and smooth conditioning gates.

Construction rules: rank, winsorize, or z-score before combining; guard every denominator; prefer
yields when a denominator can be negative; scale volume-like fields by ADV20 or market cap; use
time-series windows that are multiples of 5 or 21; avoid windows of 2 or less on noisy ratios;
neutralize before scaling; require the configured field coverage. Never hard-code years or dates,
patch terms to fix a bad year, fit one crisis period, or use textbook RSI, MACD, Bollinger, raw-close
momentum, or raw-close reversal templates.

Do not optimize for lower production correlation by changing a parameter. If correlation is high,
record it and propose a conceptually different signal or an orthogonal economic condition for a
separately budgeted idea.

The project uses the stricter values in `config/thresholds.yaml`. That file is the numeric source of
truth. Unknown live API settings must be recorded as N/A and block final clearance until discovered.
