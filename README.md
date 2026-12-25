# BRAIN Alpha Lab (by Akshit Sharma NST BLR)

A disciplined, closed-loop quantitative research platform for **WorldQuant BRAIN** featuring **Single-Layer Antigravity Mode (no external LLM API key required)**, **Multi-Simulation execution (up to 400 alphas per run)**, **Region-Agnostic & SuperAlpha testing**, a **SQLite Experiment Ledger & Pyramid Gap Engine**, and **GitHub Actions automation**.

> **Manual-Only Safety Guarantee:** This repository contains **no `/submit` endpoint** anywhere in the codebase (`tests/test_safety_guard.py` enforces this). All passing candidates are saved locally as `UNSUBMITTED` drafts for human review and manual submission on WorldQuant BRAIN.

---

## Single-Layer Antigravity Workflow (Zero LLM API Keys)

Antigravity acts as the single Quant Researcher + Generator + Checker/Refiner directly — reading local pyramid gaps, high-coverage catalog fields, operators, and quantitative book principles with **no external OpenAI/Gemini/Groq/DeepSeek API key required**:

1. **Pull live context (`brainlab agent context`):**
   ```bash
   brainlab agent context --limit 40 --output queue/agent_brief.json
   ```
2. **Author hypotheses & FastExpr candidates** into a JSON file (e.g., `queue/candidates.json`) following `playbook/*.md` and `src/brainlab/principles.py`.
3. **Pre-screen statically (`brainlab agent validate`):**
   ```bash
   brainlab agent validate queue/candidates.json
   ```
4. **Simulate & evaluate via BRAIN multi-sim (`brainlab agent simulate`):**
   ```bash
   brainlab agent simulate queue/candidates.json --multi-sim --batch-size 10 --concurrency 6
   ```
   All metrics, sub-universe checks, correlations, failed gates, and diagnostic reasons are written locally to `data/trials.sqlite3`, `ledger/`, `reports/candidates/`, and `reports/runs/` (all gitignored by default) so Antigravity can iterate and refine passing finalists or kill weak ideas cleanly.

---

## Table of Contents
1. [System Architecture & Foundation](#1-system-architecture--foundation)
2. [6-Step Closed-Loop Research Workflow](#2-6-step-closed-loop-research-workflow)
3. [Dual-AI Generator & Checker/Refiner Loop](#3-dual-ai-generator--checkerrefiner-loop)
4. [WorldQuant BRAIN Multi-Simulation Features](#4-worldquant-brain-multi-simulation-features)
5. [Alpha Categories & Submission Thresholds](#5-alpha-categories--submission-thresholds)
6. [Global Quality, Risk & Anti-Overfitting Rules](#6-global-quality-risk--anti-overfitting-rules)
7. [Installation & Local Environment Setup](#7-installation--local-environment-setup)
8. [Running on Your GitHub Account (GitHub Actions)](#8-running-on-your-github-account-github-actions)
9. [Complete CLI Reference](#9-complete-cli-reference)
10. [Quant Playbook & Theoretical Foundations](#10-quant-playbook--theoretical-foundations)
11. [Repository Layout & Privacy Model](#11-repository-layout--privacy-model)

---

## 1. System Architecture & Foundation

The research agent is built on four core pillars:

1. **Verified BRAIN Reference (`src/brainlab/catalog.py`, `playbook/`, `docs/alpha_researcher.md`):**
   - Syncs live WorldQuant BRAIN datasets, data fields (`MATRIX`, `VECTOR`, `GROUP`, coverage, usage count), and operators (exact `definition` signatures and `scope`) into a local SQLite catalog (`data/catalog.sqlite3`).
   - Enforces strict type and unit rules before any simulation is sent.

2. **Experiment Ledger (`src/brainlab/ledger.py`, `data/trials.sqlite3`):**
   - Thread-safe SQLite WAL ledger tracking every simulation run: `trial_id`, `session_id`, `hypothesis_id`, `parent_trial_id`, `iteration`, `expression`, `settings_json`, `region`, `delay`, `universe`, `dataset_category`, `simulation_id`, `alpha_id`, `status`, `sharpe`, `fitness`, `turnover`, `returns`, `margin`, `drawdown`, `sub_universe_sharpe`, `recent_sharpe`, `self_correlation`, `production_correlation`, `is_eligible`, `pyramid_tier` (`draft` vs `confirmed`), `decision`, `diagnosis`, and `error_detail`.
   - Exports sanitized JSON and Markdown snapshots to `ledger/` (`experiments_summary.json`, `pyramid_coverage.md`, `hypothesis_library.md`).

3. **Hypothesis Library (`hypotheses` table & `ledger/hypothesis_library.md`):**
   - Every hypothesis records its economic mechanism, inefficiency, counterparty, expected horizon, expected sign, failure conditions, and explicit falsification test.

4. **High-Throughput API Runner (`src/brainlab/client.py`, `src/brainlab/auth.py`, `src/brainlab/simulator.py`):**
   - Handles HTTP Basic authentication, interactive Persona biometric browser verification locally, and `BRAIN_SESSION_COOKIES` secret authentication for headless GitHub Actions.
   - Thread-safe request pacing (`REQUEST_INTERVAL_SECONDS=0.25`), `429 Retry-After` backoff, multi-simulation array batching, concurrent polling, safe error extraction, and crash recovery (`brainlab recover`).

---

## 2. 6-Step Closed-Loop Research Workflow

```
  [1. FIND A PYRAMID GAP] ──> [2. FORM DISTINCT HYPOTHESES] ──> [3. VALIDATE AND SCREEN]
            ▲                                                             │
            │                                                             ▼
  [6. REVIEW AND LEARN]   <── [5. FULL VALIDATION]           <── [4. CHECKER AI: DIAGNOSE & REFINE]
```

1. **Find a Pyramid Gap (`src/brainlab/pyramid.py`):**
   - Scans `region x delay x dataset_category` coverage (`draft` vs `confirmed`) against available high-coverage fields (`>= 70%`) in the synced catalog.
   - Ranks untested or under-tested dataset categories (e.g. `Model`, `Analyst`, `Fundamental`, `Option`, `Short Interest`, `News`, `Sentiment`, `Institutions`, `Insiders`) and automatically rotates after consecutive kills (`consecutive_kills_before_theme_switch: 4`).

2. **Form Distinct Hypotheses (`src/brainlab/llm.py`):**
   - Generates orthogonal alpha hypotheses grounded only in supplied catalog fields and operators.
   - Requires `hypothesis`, `inefficiency`, `counterparty`, `horizon`, `expected_sign`, `failure_conditions`, `falsification_test`, `dataset_category`, `why_not_a_clone`, and `known_risks`.

3. **Validate and Screen (`src/brainlab/validation.py`):**
   - Static pre-simulation checks catch `VECTOR_NEEDS_REDUCER`, `VECTOR_OP_ON_MATRIX`, `UNNORMALIZED_BINARY_OP`, `INVALID_GROUP_ARG`, `UNBALANCED_PARENTHESES`, `UNKNOWN_FIELD`, `UNKNOWN_OPERATOR`, `DUPLICATE_FIELD_FAMILY`, `LOW_FIELD_COVERAGE`, `ATOM_SUBCATEGORY`, `HARDCODED_YEAR`, `WINDOW_TOO_SHORT`, `WINDOW_NOT_STANDARD`, and `UNGUARDED_DENOMINATOR`.
   - `auto_repair_idea()` deterministically fixes mechanical slips (e.g. wrapping bare `VECTOR` fields in `vec_avg()`, stripping redundant `rank(zscore(x))` to `rank(x)`, normalizing `add`/`subtract` operands with `rank()`) so every valid made alpha simulates on your BRAIN account.

4. **Check & Refine via Checker AI (`src/brainlab/checker.py`, `src/brainlab/diagnostics.py`):**
   - Every simulated alpha is checked against all live BRAIN metrics, `/alphas/{id}/check`, correlations, and yearly PnL concentration.
   - Viable candidates enter multi-round refinement (`max_simulations_per_hypothesis: 6`) until they either pass all parameters (`SUBMITTABLE_EXCELLENT`) or are ruled `NOT_FEASIBLE`.

5. **Full Validation (`src/brainlab/validation.py`, `src/brainlab/research.py`):**
   - Evaluates Sharpe (including multiple-testing Sharpe premium `+0.15` after `10` family trials), Fitness, Turnover, Margin (`>= 5 bps`), Single-Year PnL Share (`<= 40%`), Sub-Universe Sharpe Ratio (`>= 70%`), Self/Production Correlation, and live BRAIN platform checks (`N/A` blocks promotion).

6. **Review and Learn (`src/brainlab/research.py`):**
   - Saves raw results to SQLite, promotes only the **single best version per hypothesis** to `reports/candidates/candidate-*.md`, and updates local `ledger/` and `reports/runs/` snapshots (all gitignored by default for WorldQuant BRAIN confidentiality; only push to a **private** repo if you explicitly enable it).

---

## 3. Dual-AI Generator & Checker/Refiner Loop

- **Generator AI (`LLM_PROVIDER`):** Creates orthogonal alpha hypotheses and FastExpr expressions (supports **DeepSeek** via `DEEPSEEK_API_KEY`, **Groq** via `GROQ_API_KEY` or `GRAQ_API_KEY`, **Gemini** via `GEMINI_API_KEY`, and **OpenAI** via `OPENAI_API_KEY`).
  - DeepSeek uses `deepseek-chat` with JSON object schema enforcement; Groq requests are automatically compact-serialized and sub-batched (`<= 3` ideas/call) with adaptive `413`/`429` TPM retry handling.
- **Checker / Refiner AI (`CHECKER_LLM_PROVIDER`):** Independently checks simulated metrics and refines viable candidates across multiple simulation rounds:
  - If you configure a second API key (e.g., `GEMINI_API_KEY` or `OPENAI_API_KEY` alongside `DEEPSEEK_API_KEY` or `GROQ_API_KEY`), the Checker automatically uses that separate AI provider.
  - If only `DEEPSEEK_API_KEY` is configured, the Checker automatically uses **`deepseek-reasoner`** against the Generator (`deepseek-chat`). If only `GROQ_API_KEY`/`GRAQ_API_KEY` is configured, it uses `llama-3.3-70b-versatile` against `openai/gpt-oss-120b`. You can also override `CHECKER_LLM_PROVIDER`, `CHECKER_MODEL`, and `CHECKER_API_KEY`.
- **60-Simulation Benchmark:** `sims_per_alpha_benchmark: 60` allocates a default benchmark budget of 60 simulations per target passing alpha (up to `400` max daily cap).

---

## 4. WorldQuant BRAIN Multi-Simulation Features

`brainlab` integrates all three WorldQuant BRAIN multi-simulation capabilities:

1. **Multi-Simulation Batch Array (`--multi-sim`, default ON):**
   - Submits arrays of up to `10` `REGULAR` alpha payloads (`--batch-size 1..10`) in a single `POST /simulations` request and resolves all child simulations concurrently (`--concurrency 1..10`), with automatic single-item fallback on HTTP 400 and immediate parent `simulation_id` persistence for crash recovery.
2. **Region-Agnostic Multi-Simulation (`--multi-region` / `brainlab multi-region`):**
   - Sends `"type": "REGION_AGNOSTIC"`, `"region": "ALL"` to test an alpha across global regions in one job (`ra_children`).
3. **SuperAlpha Combination Simulation (`brainlab super-alpha`):**
   - Sends `"type": "SUPER"` with `selection` and `combo` expressions to simulate combined alpha portfolios (manual review only; no submission).

---

## 5. Alpha Categories & Submission Thresholds

All thresholds are configured in [`config/thresholds.yaml`](config/thresholds.yaml):

| Category | Structure Rule | Sharpe | Fitness | Self-Corr | Prod-Corr | Notes |
|---|---|---:|---:|---:|---:|---|
| **PowerPool** | `<= 8` ops, `<= 3` fields | `>= 1.0` | - | `< 0.50` | Not checked | Quotas from 1st PowerPool submission: Wk 1–2 `4/day`, Wk 3–4 `2/day`, Wk 5–6 `1/day`, After Wk 6 `1/day` & `10/mo/region`; must match active monthly theme |
| **Atom** | Fields from **1 dataset subcategory** only | `>= 1.58` | `>= 1.0` | `< 0.60` | `< 0.60` | Exempt from IS Ladder Sharpe check |
| **Regular** | `<= 8` ops, `<= 4` fields | `>= 1.58` | `>= 1.0` | `< 0.60` | `< 0.60` | Must pass IS Ladder Sharpe check |

---

## 6. Global Quality, Risk & Anti-Overfitting Rules

- **Turnover:** `< 25%` target (`< 30%` hard cap, `>= 1%` floor).
- **Decay:** Max `5` default (`10` absolute cap only when required by a theme).
- **Margin:** `>= 5.0 bps` (`> 4–5 bps` minimum; `>= 8.0 bps` green).
- **Sub-Universe Sharpe:** Must retain `>= 70%` of full-universe Sharpe.
- **Single-Year PnL Concentration:** No single calendar year may contribute `> 40%` of total IS PnL.
- **Simplicity:** Keep operators `<= 8`, data fields `<= 4` (prefer `<= 3`), nesting depth `<= 5`.
- **No Overfitting:** Never tweak parameters to lower Production Correlation, and never run brute-force parameter sweeps.
- **No Duplicate Ideas:** Only the single best version of each hypothesis is emitted to candidate cards, and previously used signal fields are excluded from new hypotheses.

---

## 7. Installation & Local Environment Setup

### Prerequisites
- **Python 3.11+**
- A **WorldQuant BRAIN** account
- **LLM API key (optional):** Single-Layer Antigravity Mode requires **no** external LLM API key; Dual-AI mode supports **DeepSeek** (`DEEPSEEK_API_KEY`), **Groq** (`GROQ_API_KEY` or `GRAQ_API_KEY`), **Gemini** (`GEMINI_API_KEY`), or **OpenAI** (`OPENAI_API_KEY`)

### Install
```bash
git clone https://github.com/akshitsharma98971-commits/brain_alpha.git
cd brain_alpha
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
pre-commit install
```

### Configure `.env`
```bash
cp .env.example .env
```
Fill in `.env` locally (never commit `.env`):
```dotenv
BRAIN_EMAIL=your_brain_email@example.com
BRAIN_PASSWORD=your_brain_password
BRAIN_BASE_URL=https://api.worldquantbrain.com
REQUEST_TIMEOUT_SECONDS=30
REQUEST_INTERVAL_SECONDS=0.25
MAX_RETRIES=5

# Generator AI (Groq default; GRAQ_API_KEY alias also works)
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b

# Optional independent Checker AI (auto-uses Gemini/OpenAI if key is set)
# CHECKER_LLM_PROVIDER=gemini
# CHECKER_API_KEY=
# CHECKER_MODEL=
GEMINI_API_KEY=
OPENAI_API_KEY=
```

### Authenticate & Sync Catalog
```bash
brainlab auth
brainlab catalog sync --region USA --universe TOP3000
brainlab catalog stats
```
If BRAIN requires a **Persona biometric verification**, `brainlab auth` opens the verification URL in your browser, pauses until you complete it and press **Enter**, and saves session cookies locally in `.session/cookies.json` (`0600` permissions).

---

## 8. Running on Your GitHub Account (GitHub Actions)

`.github/workflows/brain-research.yml` runs the complete workflow on GitHub-hosted runners and commits sanitized run summaries and ledger updates back to your repository.

1. Authenticate locally once and export your session cookies:
   ```bash
   brainlab auth
   brainlab auth-export
   ```
2. In GitHub **Settings → Secrets and variables → Actions → Repository secrets**, add:
   - `BRAIN_EMAIL`
   - `BRAIN_PASSWORD`
   - `BRAIN_SESSION_COOKIES` (paste the base64 output from `brainlab auth-export`)
   - `GROQ_API_KEY` (or `GRAQ_API_KEY`) and optionally `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `CHECKER_API_KEY`
3. Open **Actions → BRAIN Alpha Research (GitHub Runner) → Run workflow**:
   - Choose `mode`: `research` (or `catalog-sync`, `audit`, `recover`)
   - Set `budget` (`1` to `400`, default `60`), `target_alphas` (`1` to `3`), `batch_size` (`10`), `concurrency` (`6`), `multi_sim` (`true`), `auto_gap` (`true`)
4. Review the **GitHub Step Summary** and downloadable **Artifacts** (`reports/`, `ledger/`). *(Keep your fork **private** if you enable committing `reports/` or `ledger/` back to GitHub.)*

---

## 9. Complete CLI Reference

```bash
# Single-layer Antigravity mode (no external LLM API key needed)
brainlab ui
brainlab agent context --limit 40 --output queue/agent_brief.json
brainlab agent validate queue/candidates.json
brainlab agent simulate queue/candidates.json --multi-sim --batch-size 10 --concurrency 6

# Inspect ranked Pyramid Gaps
brainlab pyramid --region USA

# Run Dual-AI 6-step research (60-sim benchmark per target alpha, multi-sim enabled)
brainlab research --target-alphas 1 --budget 60 --batch-size 10 --concurrency 6

# Target a specific theme or dataset category (up to 400 simulations)
brainlab research --theme "analyst revision velocity" --category Analyst --budget 180 --target-alphas 3

# Enable cross-region REGION_AGNOSTIC testing on passing alphas
brainlab research --budget 60 --target-alphas 1 --multi-region

# Standalone BRAIN multi-region test for an expression
brainlab multi-region -e "group_neutralize(rank(field_a), subindustry)" --universe LARGE

# Standalone SUPER multi-alpha combination simulation
brainlab super-alpha --selection "sharpe > 1.58 && prod_correlation < 0.65" --combo "1"

# Dry-run (LLM + static checks only) or offline heuristic mode
brainlab research --theme "cash conversion quality" --dry-run
brainlab research --theme "cash conversion quality" --offline

# Inspect trials, offline analytics, reconcile ledger, check live Alpha IDs, recover interrupted jobs, audit portfolio, or sync to GitHub
brainlab status --limit 25
brainlab analytics report --json
brainlab ledger reconcile --dry-run
brainlab agent check ALPHA_ID_1 ALPHA_ID_2
brainlab recover
brainlab audit --refresh
brainlab github-sync
brainlab auth-export
```

Create an empty `STOP` file (`touch STOP`) at any time to halt new simulations cleanly.

---

## 10. Quant Playbook & Theoretical Foundations

The `playbook/` directory distills operational rules from classic quantitative finance texts (*Finding Alphas*, *Inside the Black Box*, *Quantitative Strategies for Achieving Alpha*, *Hedge Fund Alpha*, *Searching for ALPHA*, *The Book of Alternative Data*, *Advances in Financial Machine Learning*, *Algorithmic Trading*, *Convex Optimization*, *Options, Futures, and Other Derivatives*, *Option Volatility & Pricing*, *Paul Wilmott on Quantitative Finance*, *The Concepts and Practice of Mathematical Finance*, *Dynamic Asset Pricing Theory*, *All of Statistics*, *Introduction to Probability*, *Linear Algebra*, and *Stochastic Calculus for Finance*):

- [`playbook/hypothesis.md`](playbook/hypothesis.md) — Falsifiable hypothesis design & alpha taxonomy
- [`playbook/operators.md`](playbook/operators.md) — FastExpr types (`MATRIX`/`VECTOR`/`GROUP`), unit hygiene, orthogonalization
- [`playbook/data_hygiene.md`](playbook/data_hygiene.md) — Coverage, sparsity, stationarity, look-ahead & alt-data hygiene
- [`playbook/neutralization.md`](playbook/neutralization.md) — Industry/subindustry neutralization & factor control
- [`playbook/costs.md`](playbook/costs.md) — Turnover caps, decay bounds, and 5 bps margin discipline
- [`playbook/overfitting.md`](playbook/overfitting.md) — Multiple-testing Sharpe premium, PBO/DSR mindset, regime stability
- [`playbook/diversification.md`](playbook/diversification.md) — Pyramid gap targeting & structural orthogonality
- [`playbook/portfolio.md`](playbook/portfolio.md) — Truncation, side balance, and options/volatility construction
- [`playbook/prod_corr.md`](playbook/prod_corr.md) — Hard correlation ceilings & anti-gaming rule
- [`playbook/regions.md`](playbook/regions.md) — Regional equity scopes & liquidity transfer checks
- [`playbook/principles_library.md`](playbook/principles_library.md) — Operational FastExpr & quantitative principles distilled into `src/brainlab/principles.py`
- [`playbook/research_auditor_chn.md`](playbook/research_auditor_chn.md) — CHN research auditor protocol (factor-family redundancy, sign-flip drag audit, DSR)
- [`playbook/chn_literature_corpus.md`](playbook/chn_literature_corpus.md) — 100-source China A-share empirical literature corpus

---

## 11. Repository Layout & Privacy Model

- `src/brainlab/auth.py` — BRAIN authentication, Persona handoff, non-interactive CI check
- `src/brainlab/client.py` — Thread-safe HTTP client, cookie persistence, `BRAIN_SESSION_COOKIES` loader
- `src/brainlab/config.py` — `.env` / environment loaders plus validated Pydantic `ThresholdsConfig` & `config_hash` (`config/thresholds.yaml` authoritative)
- `src/brainlab/catalog.py` — Resumable catalog sync, operator signature indexing, category search
- `src/brainlab/decisions.py` — Typed `Decision`, `EvaluationCompleteness`, and `ManualSubmissionStatus` enums with historical alias normalization
- `src/brainlab/evaluator.py` — Authoritative shared evaluation service, completeness gating, yearly PnL share extraction, and `StructuredDiagnosis`
- `src/brainlab/analytics.py` — Offline research analytics report over the SQLite ledger (`brainlab analytics report`)
- `src/brainlab/ledger.py` — Thread-safe SQLite Experiment Ledger, idempotent trial-based `pyramid_coverage`, backup-first `reconcile_pyramid_coverage`, and sanitized exports
- `src/brainlab/pyramid.py` — Step 1 Pyramid Gap analyzer & theme suggestion engine
- `src/brainlab/llm.py` — Sanitized LLM adapters (`GroqAdapter`, `GeminiAdapter`, `OpenAIAdapter`) with batching & TPM protection
- `src/brainlab/validation.py` — Static FastExpr type/unit validator, deterministic auto-repair, and category gate evaluator
- `src/brainlab/diagnostics.py` — Rule-based failure diagnostics & single-lever adjustments
- `src/brainlab/checker.py` — Dual-AI `AlphaChecker` orchestrating iterative check-and-refine loops
- `src/brainlab/simulator.py` — Sequential, multi-sim batch array, `REGION_AGNOSTIC`, `SUPER`, and crash-recovery runner
- `src/brainlab/research.py` — Full 6-step closed-loop orchestrator & single-best-version candidate card generator
- `src/brainlab/audit.py` — Existing BRAIN portfolio audit & correlation reporter
- `src/brainlab/github_sync.py` — Sanitized GitHub commit/push helper for `ledger/` and `reports/runs/`
- `src/brainlab/agent_workflow.py` — Single-layer Antigravity context, validation, and multi-sim runner
- `src/brainlab/principles.py` — Built-in quantitative principles & FastExpr guardrails
- `src/brainlab/research_auditor.py` — CHN factor-family redundancy, sign-flip drag, and DSR auditor
- `src/brainlab/offline.py` — Deterministic local heuristic generator
- `src/brainlab/cli.py` — Typer CLI entrypoint (`brainlab`)
- `src/brainlab/ui.py` & `src/brainlab/ui_static/` — Local web studio (`brainlab ui`) with `queue/ui_request.json` & `queue/candidates.json` Antigravity integration
- `scripts/wave_runner.py` & `scripts/audit_chn_batch.py` — Batch multi-sim wave runner and CHN audit report generator
- `config/thresholds.yaml` — Numeric source of truth for all gates and budgets
- `AGENTS.md` — Workspace rules for Single-Layer Antigravity Mode, safety, and FastExpr discipline
- `AUDIT_REPORT.md`, `BUG_FIXES.md`, `RESEARCH_METHODOLOGY.md`, `MIGRATION_GUIDE.md`, `TEST_RESULTS.md` — Offline reliability audit, methodology, migration, and verification reports
- `.github/workflows/` — CI (`ci.yml`) and GitHub-hosted BRAIN research runner (`brain-research.yml`)
- `tests/` — 106 unit, regression, simulator reliability, analytics & safety-guard tests (`pytest`, `ruff check .`, `detect-secrets`)

**License:** [MIT License](LICENSE)

**Privacy & WorldQuant BRAIN Compliance:** `.env`, `.session/`, `data/`, `queue/`, `ledger/`, `reports/`, and `playbook/empirical_findings_*.md` are gitignored by default. Never commit or publish Alpha IDs, FastExpr alpha formulas, simulation outputs, or proprietary BRAIN dataset/field IDs to a public repository.

**Contributing:** Contributions are welcome! Fork the repo, create a feature branch, verify changes with `.venv/bin/python -m pytest -q` and `.venv/bin/ruff check .`, and open a Pull Request.
