"""Sanitized GitHub repository sync for experiment ledger and run logs (never secrets)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from brainlab.ledger import TrialLedger

SAFE_TRACKED_PATHS = ("ledger", "reports/runs")


class GitHubSyncError(RuntimeError):
    """Git commit or push of sanitized research artifacts failed."""


def sync_results_to_github(
    *,
    repo_root: Path | None = None,
    ledger: TrialLedger | None = None,
    commit_message: str = "Update sanitized BRAIN simulation ledger and run logs",
    push: bool = True,
) -> dict[str, str]:
    """Export sanitized ledger snapshots and optionally commit & push to origin."""
    root = repo_root or Path.cwd()
    active_ledger = ledger or TrialLedger()
    artifacts = active_ledger.write_ledger_artifacts(root / "ledger")

    paths_to_stage = [p for p in SAFE_TRACKED_PATHS if (root / p).exists()]
    if not paths_to_stage:
        return {"status": "nothing_to_sync", "summary_json": str(artifacts["summary_json"])}

    env = os.environ.copy()
    venv_bin = str(Path(sys.executable).parent)
    env["PATH"] = f"{venv_bin}{os.pathsep}{env.get('PATH', '')}"

    def run_git(*args: str) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            raise GitHubSyncError(f"git {' '.join(args)} failed: {err}")
        return proc.stdout.strip()

    run_git("add", "--", *paths_to_stage)
    staged = run_git("diff", "--cached", "--name-only")
    if not staged:
        return {"status": "up_to_date", "summary_json": str(artifacts["summary_json"])}

    run_git("commit", "-m", commit_message)
    if push:
        run_git("push", "origin", "HEAD")
        return {
            "status": "pushed",
            "files": staged,
            "summary_json": str(artifacts["summary_json"]),
        }
    return {
        "status": "committed",
        "files": staged,
        "summary_json": str(artifacts["summary_json"]),
    }
