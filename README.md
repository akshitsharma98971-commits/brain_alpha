# BRAIN Alpha Lab

Local research tooling for WorldQuant BRAIN. Every candidate remains manual-only; this project does not include a submission feature. It does not send credentials, cookies, session objects, or raw market data to an LLM.

## Stage 1: install and authenticate

Requirements: Python 3.11 or newer. The current machine may have an older Python; install Python 3.11+ before creating the virtual environment.

### macOS / Linux (bash)

```bash
cd brain-alpha-lab
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
pre-commit install
cp .env.example .env
# Edit .env locally. Do not paste credentials into chat or commit this file.
brainlab auth
pytest
ruff check .
```

### Windows (PowerShell)

```powershell
Set-Location brain-alpha-lab
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
pre-commit install
Copy-Item .env.example .env
# Edit .env locally. Do not paste credentials into chat or commit this file.
brainlab auth
pytest
ruff check .
```

Authentication uses HTTP Basic from the local environment and stores the returned session only in the in-memory `requests.Session`. A biometric/persona challenge is never automated: the client displays only a verification URL supplied by the API, waits for you to finish in your browser, then polls that supplied URL. The exact live challenge shape has not been verified; if the account response does not expose a verification URL this version stops with the API error rather than guessing an endpoint.

Never put passwords, cookies, session headers, or market/fundamental values into an LLM prompt. Stage 1 makes no live API calls during tests.

