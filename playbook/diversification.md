# Diversification & Pyramid Gap Strategy

Grounded in *Finding Alphas* (Tulchinsky), *Hedge Fund Alpha* (Longo), and *Searching for ALPHA* (Warwick).

## 1. Optimizing Portfolio Marginal Contribution
- A standalone high-Sharpe alpha that correlates `> 0.70` with existing alphas adds almost zero marginal Sharpe to the combined book.
- Track coverage across the **Pyramid** (`region x delay x dataset_category`) distinguishing **draft** (simulated/screened) vs **confirmed** (full validation passed).
- Always prioritize **Pyramid Gaps** where high-coverage catalog datasets exist (`Fundamental`, `Analyst`, `Model`, `Option`, `Short Interest`, `News`, `Sentiment`, `Institutions`, `Insiders`, `Imbalance`) that have few or zero confirmed alphas.

## 2. Structural Orthogonality
- Combine genuinely distinct information sources (e.g. option implied-vs-realized volatility skew + balance-sheet cash conversion, or analyst dispersion + short-interest crowding) rather than minor variations of price-volume momentum.
- Never reuse the same core field IDs within a research campaign (`DUPLICATE_FIELD_FAMILY`).
