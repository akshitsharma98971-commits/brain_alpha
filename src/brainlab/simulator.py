"""Bounded full-simulation client and persistent trial budget ledger."""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import requests

from brainlab.llm import AlphaIdea

DEFAULT_TRIAL_DB = Path("data/trials.sqlite3")
LOCAL_TIMEZONE = ZoneInfo("Asia/Kolkata")


class SimulationError(RuntimeError):
    """A full simulation could not be started or completed."""


class BudgetExceeded(SimulationError):
    """The configured session or daily simulation budget has been used."""


class StopRequested(SimulationError):
    """The project STOP file prevents starting another simulation."""


class TrialLedger:
    def __init__(self, path: Path = DEFAULT_TRIAL_DB) -> None:
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute(
            """CREATE TABLE IF NOT EXISTS simulation_trials (
                trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                local_day TEXT NOT NULL,
                hypothesis_id TEXT NOT NULL,
                alpha_id TEXT,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                result_json TEXT
            )"""
        )
        connection.commit()
        return connection

    @staticmethod
    def new_session_id() -> str:
        return str(uuid4())

    def counts(self, session_id: str) -> tuple[int, int]:
        local_day = datetime.now(LOCAL_TIMEZONE).date().isoformat()
        with self._connect() as connection:
            session_count = connection.execute(
                "SELECT COUNT(*) FROM simulation_trials WHERE session_id = ?", (session_id,)
            ).fetchone()[0]
            daily_count = connection.execute(
                "SELECT COUNT(*) FROM simulation_trials WHERE local_day = ?", (local_day,)
            ).fetchone()[0]
        return int(session_count), int(daily_count)

    def start_trial(
        self,
        *,
        session_id: str,
        hypothesis_id: str,
        session_budget: int,
        daily_cap: int,
        hypothesis_cap: int,
    ) -> int:
        session_count, daily_count = self.counts(session_id)
        if session_count >= session_budget:
            raise BudgetExceeded("Session simulation budget is exhausted.")
        if daily_count >= daily_cap:
            raise BudgetExceeded("Daily simulation cap is exhausted.")
        with self._connect() as connection:
            hypothesis_count = connection.execute(
                "SELECT COUNT(*) FROM simulation_trials WHERE hypothesis_id = ?",
                (hypothesis_id,),
            ).fetchone()[0]
        if hypothesis_count >= hypothesis_cap:
            raise BudgetExceeded("Simulation limit for this hypothesis is exhausted.")
        now = datetime.now(LOCAL_TIMEZONE)
        with self._connect() as connection:
            cursor = connection.execute(
                """INSERT INTO simulation_trials
                (session_id, local_day, hypothesis_id, status, created_at)
                VALUES (?, ?, ?, ?, ?)""",
                (session_id, now.date().isoformat(), hypothesis_id, "IN_PROGRESS", now.isoformat()),
            )
            return int(cursor.lastrowid)

    def finish_trial(
        self,
        trial_id: int,
        *,
        status: str,
        alpha_id: str | None,
        result: dict[str, Any],
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """UPDATE simulation_trials SET status = ?, alpha_id = ?, result_json = ?
                WHERE trial_id = ?""",
                (status, alpha_id, json.dumps(result, ensure_ascii=False, default=str), trial_id),
            )


class BrainSimulator:
    def __init__(
        self,
        client: Any,
        *,
        ledger: TrialLedger | None = None,
        stop_file: Path = Path("STOP"),
        sleep_fn=time.sleep,
        max_polls: int = 120,
    ) -> None:
        self.client = client
        self.ledger = ledger or TrialLedger()
        self.stop_file = stop_file
        self.sleep = sleep_fn
        self.max_polls = max_polls

    def simulate(
        self,
        idea: AlphaIdea,
        *,
        hypothesis_id: str,
        session_id: str,
        session_budget: int,
        daily_cap: int,
        hypothesis_cap: int = 3,
    ) -> dict[str, Any]:
        """Run one full simulation; this method never calls any submit endpoint."""
        if self.stop_file.exists():
            raise StopRequested("STOP file exists; no new simulation was started.")
        trial_id = self.ledger.start_trial(
            session_id=session_id,
            hypothesis_id=hypothesis_id,
            session_budget=session_budget,
            daily_cap=daily_cap,
            hypothesis_cap=hypothesis_cap,
        )
        settings = idea.settings.model_dump(by_alias=True)
        settings.setdefault("visualization", False)
        settings.setdefault("testPeriod", "P0Y0M0D")
        settings.setdefault("maxTrade", "OFF")
        request_body = {
            "type": "REGULAR",
            "regular": idea.expression,
            "settings": settings,
        }
        try:
            response = self.client.request("POST", "/simulations", json=request_body)
            location = response.headers.get("Location")
            body = response.json() if response.content else {}
            if _is_complete(body):
                result = body
            else:
                if not location:
                    raise SimulationError(
                        "BRAIN accepted the simulation without a completion link; "
                        "no simulation ID was guessed."
                    )
                result = self._poll(location, response.headers.get("Retry-After"))
            alpha_id = _find_alpha_id(result)
            status = "COMPLETED" if alpha_id else "COMPLETED_NO_ALPHA_ID"
            self.ledger.finish_trial(
                trial_id, status=status, alpha_id=alpha_id, result=result
            )
            return {"trial_id": trial_id, "alpha_id": alpha_id, "status": status, "result": result}
        except Exception as exc:
            self.ledger.finish_trial(
                trial_id,
                status="FAILED",
                alpha_id=None,
                result={"error_type": type(exc).__name__, "message": _safe_error(exc)},
            )
            raise

    def _poll(self, location: str, retry_after: str | None) -> dict[str, Any]:
        for _ in range(self.max_polls):
            self.sleep(_retry_after(retry_after, default=2.0))
            response = self.client.request("GET", location)
            body = response.json() if response.content else {}
            if response.status_code in (200, 201, 204) and _is_complete(body):
                return body
            status = str(body.get("status", "")).lower() if isinstance(body, dict) else ""
            if status in {"error", "failed", "failure"}:
                raise SimulationError("BRAIN reported a simulation error; response body omitted.")
            if response.status_code not in (200, 201, 202, 204, 429):
                raise SimulationError(
                    f"Simulation polling failed with HTTP {response.status_code}; "
                    "response body omitted."
                )
            retry_after = response.headers.get("Retry-After")
        raise SimulationError("Simulation polling timed out; the in-flight job was not cancelled.")


def _retry_after(value: str | None, *, default: float) -> float:
    try:
        return max(0.0, min(float(value), 60.0)) if value else default
    except ValueError:
        return default


def _is_complete(payload: object) -> bool:
    if not isinstance(payload, dict):
        return False
    status = str(payload.get("status", "")).lower()
    if status in {"complete", "completed", "done", "success", "succeeded"}:
        return True
    return _find_alpha_id(payload) is not None


def _find_alpha_id(payload: object) -> str | None:
    if isinstance(payload, dict):
        for key in ("alpha", "alpha_id", "alphaId"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value
            if isinstance(value, dict):
                alpha_id = value.get("id")
                if alpha_id is not None:
                    return str(alpha_id)
        for key, value in payload.items():
            if key in {"id", "simulation_id", "simulationId"}:
                continue
            found = _find_alpha_id(value)
            if found:
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = _find_alpha_id(value)
            if found:
                return found
    return None


def _safe_error(error: Exception) -> str:
    if isinstance(error, requests.HTTPError) and error.response is not None:
        return f"HTTP {error.response.status_code}; response body omitted"
    return str(error)[:500]
