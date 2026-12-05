# BRAIN Alpha Lab(by Akshit Sharma NST BLR)

Local research tooling for **WorldQuant BRAIN**. Every candidate remains manual-only: this project contains **no submission feature** and never sends credentials, cookies, session objects, or raw market data to an LLM.

---

## Safety & Privacy Model

- **Manual-only workflow:** No `/submit` endpoint exists anywhere in the codebase (`tests/test_safety_guard.py` enforces this).
- **Local secrets stay local:** `.env`, `.session/`, `data/`, `reports/`, `queue/`, and `.venv/` are all gitignored.
- **Sanitized LLM inputs:** Only catalog metadata, used field IDs, alpha metrics, and journal summaries are sent to the selected model provider—never passwords, cookies, headers, or raw price/fundamental values.
- **Bounded budgets & kill switch:** Simulation counts are capped by `config/thresholds.yaml` and tracked in local SQLite. Creating a `STOP` file in the repository root halts further simulations.

---

## Prerequisites

- **Python 3.11 or newer** (`python3.11 --version`) or [`uv`](https://docs.astral.sh/uv/)
- A **WorldQuant BRAIN** account
- A **Gemini API key** or **OpenAI API key** for model-generated ideas; neither is needed for offline drafts

---

## 1. Install the Project

### macOS / Linux (`bash` / `zsh`)

```bash
git clone https://github.com/akshitsharma98971-commits/brain_alpha.git
cd brain_alpha
```

Using standard Python `venv`:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
pre-commit install
```

Or using `uv`:

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e '.[dev]'
pre-commit install
```

### Windows (PowerShell)

```powershell
git clone https://github.com/akshitsharma98971-commits/brain_alpha.git
Set-Location brain_alpha
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
pre-commit install
```

Verify the CLI installed properly:

```bash
brainlab --help
```

If zsh says `command not found: brainlab`, activate this repository's virtual environment and install the local package:

```bash
cd /path/to/brain_alpha
source .venv/bin/activate
python -m pip install -e .
brainlab --help
```

---

## 2. Configure Local Environment (`.env`)

Copy the template file and fill in your credentials locally (never commit `.env` or paste secrets into chat):

```bash
cp .env.example .env
```

```dotenv
# WorldQuant BRAIN credentials
BRAIN_EMAIL=your_brain_email@example.com
BRAIN_PASSWORD=your_brain_password
BRAIN_BASE_URL=https://api.worldquantbrain.com
REQUEST_TIMEOUT_SECONDS=30
MAX_RETRIES=5

# Select the Gemini adapter (or set LLM_PROVIDER=openai)
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash

# Optional OpenAI configuration
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-6.2-sol
OPENAI_REASONING_EFFORT=medium
```

---

## 3. Authenticate with WorldQuant BRAIN

Run the authentication command:

```bash
brainlab auth
```

### How authentication & Persona verification work

1. `brainlab` sends an HTTP Basic `POST` to `/authentication`.
2. If WorldQuant BRAIN requires a **Persona biometric/identity check** (`401` with `WWW-Authenticate: persona` and a `Location` URL), `brainlab` opens the verification link in your default browser and pauses.
3. Complete the verification flow in your browser until Persona finishes, then return to the terminal and press **Enter**.
4. `brainlab` polls `POST` on the server-supplied verification URL until BRAIN issues the session cookie.
5. Valid session cookies are cached locally in `.session/cookies.json` (`0700` directory / `0600` file permissions, gitignored) so subsequent `brainlab` commands reuse your authenticated session without re-triggering Persona on every CLI invocation.

> **Troubleshooting `BIOMETRICS_THROTTLED` (`HTTP 429`):**
> If multiple Persona challenges are started in a short window, BRAIN temporarily throttles new biometric logins (`HTTP 429: BIOMETRICS_THROTTLED`). Stop retrying for **10–15 minutes**, then run `brainlab auth` once.

---

## 4. Sync & Explore the Local Catalog

Download available datasets, data fields, and operators into the ignored local SQLite database (`data/catalog.sqlite3`):

```bash
brainlab catalog sync
```

By default, sync fetches `EQUITY`, `--delay 1`, `--region USA`, `--universe TOP3000`. Supported regions include `USA`, `GLB`, `EUR`, `ASI`, `CHN`, `KOR`, `TWN`, `AMR`, `IND`, `DEU`, `GBR`, and universes `TOP3000`, `TOP1000`, `TOP500` (`--delay` must be `1`):

```bash
brainlab catalog sync --region USA --universe TOP3000
```

Inspect synced metadata locally (no API calls):

```bash
brainlab catalog stats
brainlab catalog search quality
brainlab catalog operators rank
```

- Fields below `catalog.min_field_coverage` in `config/thresholds.yaml` (default `0.70`) are flagged `LOW_COVERAGE`.
- When usage counts are reported, fields below the catalog median are flagged `UNDERUSED`.

---

## 5. (Optional) Audit Your Existing BRAIN Alphas

Pull your existing alphas and check production correlation against `audit.production_correlation_limit` in `config/thresholds.yaml`:

```bash
brainlab audit
```

Useful options:
- `--status <STATUS>` — filter by alpha status
- `--refresh` — refresh cached audit records

---

## 6. Generate & Test Alpha Ideas

You can generate a single draft idea manually or run a bounded research loop.

### Option A: Single-Idea Generation (No Simulation)

1. Build a sanitized JSON context from specific catalog field IDs (and optional previously used field IDs):

```bash
brainlab llm context \
  --theme "cash conversion quality" \
  --field FIELD_ID_FROM_CATALOG \
  --used-field FIELD_ALREADY_USED \
  --output queue/context.json
```

Omit `--used-field` if you have no prior fields to exclude. Inspect `queue/context.json` to confirm it contains only catalog metadata, operator descriptions, and metrics.

2. Generate one draft candidate via the selected model provider (does not simulate or submit). The default Gemini adapter uses Google's [Interactions API](https://ai.google.dev/gemini-api/docs/get-started) with structured JSON output:

```bash
brainlab llm generate queue/context.json --output queue/idea.json
```

### Option B: Bounded AI Research Workflow

`brainlab research` selects a theme-relevant slice of your synced catalog, generates up to 3 distinct ideas, runs static syntax/complexity/template checks, optionally simulates valid candidates on BRAIN, reads metrics and platform checks, and writes JSON + Markdown candidate cards under `reports/candidates/`.

### No model API: local offline drafts

Use `--offline` to avoid OpenAI, Gemini, and BRAIN network calls entirely:

```bash
brainlab research --theme "cash conversion quality" --offline
```

This reads the existing local catalog, creates simple one-field heuristic drafts, applies static checks, and writes candidate reports. It requires `data/catalog.sqlite3` to already contain synced fields and operators. An offline run cannot sync a missing catalog, simulate returns, verify alpha quality, or identify a statistically best alpha. Candidates are labeled `OFFLINE_DRAFT` and stay `UNSUBMITTED`.

1. **Dry-run first** (calls the selected provider to generate and statically validate ideas, without authenticating to BRAIN or running simulations):

```bash
brainlab research --theme "cash conversion quality" --dry-run
```

2. **Live bounded simulation run** (after `brainlab auth` and `brainlab catalog sync`):

```bash
brainlab research --theme "cash conversion quality" --budget 10
```

- `--budget` accepts `1` to `20` (default comes from `config/thresholds.yaml`).
- To halt an active research loop between simulations, create an empty `STOP` file in the repo root (`touch STOP`).
- Because some live account-specific settings (such as test-period and max-trade/weight-cap names) and full robustness checks may not yet be verified, candidates that need additional verification are marked `NEEDS_SETTINGS_DISCOVERY` and remain `UNSUBMITTED`.

---

## 7. Run Tests & Checks

All tests use mocked HTTP and local temp storage—no live BRAIN, OpenAI, or Gemini calls are made:

```bash
pytest
ruff check .
```

To verify no secrets are staged before committing:

```bash
pre-commit run --all-files
```

---

## Repository Layout

- `src/brainlab/auth.py` — BRAIN authentication, Persona browser handoff, and `429` handling
- `src/brainlab/client.py` — Rate-paced HTTP client and `.session/cookies.json` persistence
- `src/brainlab/catalog.py` — Sync and search local BRAIN datasets, fields, and operators
- `src/brainlab/audit.py` — Portfolio alpha audit and correlation flagging
- `src/brainlab/llm.py` — Sanitized context schema and Gemini/OpenAI idea adapters
- `src/brainlab/validation.py` — Static FastExpr and threshold checks
- `src/brainlab/simulator.py` — Sequential simulation runner and SQLite trial budget ledger
- `src/brainlab/research.py` — Bounded theme-based research pipeline and candidate reports
- `config/thresholds.yaml` — Numeric gates, budgets, and coverage/turnover/Sharpe limits
- `docs/alpha_researcher.md` — Researcher prompt & alpha construction guidelines
- `playbook/` — Local research note templates
- `tests/` — Unit and safety-guard tests
