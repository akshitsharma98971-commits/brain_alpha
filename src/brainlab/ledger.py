"""Thread-safe SQLite Experiment Ledger, Hypothesis Library, and Pyramid Coverage store."""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from .decisions import ManualSubmissionStatus, is_promoted_decision, normalize_decision

DEFAULT_TRIAL_DB = Path("data/trials.sqlite3")
LOCAL_TIMEZONE = ZoneInfo("Asia/Kolkata")
NON_LOGICAL_STATUSES = ("BATCH_FALLBACK", "SUPERSEDED")


class BudgetExceeded(RuntimeError):
    """The configured session, daily, or hypothesis simulation budget has been used."""


_TRIAL_EXTRA_COLUMNS: tuple[tuple[str, str], ...] = (
    ("parent_trial_id", "INTEGER"),
    ("baseline_trial_id", "INTEGER"),
    ("family_id", "TEXT NOT NULL DEFAULT ''"),
    ("iteration", "INTEGER NOT NULL DEFAULT 1"),
    ("expression", "TEXT NOT NULL DEFAULT ''"),
    ("settings_json", "TEXT NOT NULL DEFAULT '{}'"),
    ("config_hash", "TEXT NOT NULL DEFAULT ''"),
    ("config_json", "TEXT NOT NULL DEFAULT '{}'"),
    ("region", "TEXT NOT NULL DEFAULT 'USA'"),
    ("delay", "INTEGER NOT NULL DEFAULT 1"),
    ("universe", "TEXT NOT NULL DEFAULT 'TOP3000'"),
    ("dataset_category", "TEXT NOT NULL DEFAULT ''"),
    ("simulation_id", "TEXT"),
    ("sharpe", "REAL"),
    ("fitness", "REAL"),
    ("turnover", "REAL"),
    ("returns", "REAL"),
    ("margin", "REAL"),
    ("drawdown", "REAL"),
    ("sub_universe_sharpe", "REAL"),
    ("recent_sharpe", "REAL"),
    ("self_correlation", "REAL"),
    ("production_correlation", "REAL"),
    ("is_eligible", "INTEGER"),
    ("pyramid_tier", "TEXT NOT NULL DEFAULT 'draft'"),
    ("decision", "TEXT NOT NULL DEFAULT ''"),
    ("completeness", "TEXT NOT NULL DEFAULT ''"),
    ("diagnosis", "TEXT NOT NULL DEFAULT ''"),
    ("diagnostics_json", "TEXT NOT NULL DEFAULT '{}'"),
    ("logical_attempts", "INTEGER NOT NULL DEFAULT 1"),
    ("http_attempts", "INTEGER NOT NULL DEFAULT 0"),
    ("platform_accepted", "INTEGER NOT NULL DEFAULT 0"),
    ("manual_submission_status", "TEXT NOT NULL DEFAULT 'UNSUBMITTED'"),
    ("failure_category", "TEXT NOT NULL DEFAULT ''"),
    ("infrastructure_status", "TEXT NOT NULL DEFAULT 'OK'"),
    ("eligibility_status", "TEXT NOT NULL DEFAULT 'INELIGIBLE'"),
    ("error_detail", "TEXT NOT NULL DEFAULT ''"),
)

_HYPOTHESIS_EXTRA_COLUMNS: tuple[tuple[str, str], ...] = (
    ("family_id", "TEXT NOT NULL DEFAULT ''"),
    ("baseline_trial_id", "INTEGER"),
    ("controlled_modification", "TEXT NOT NULL DEFAULT ''"),
    ("observed_outcome", "TEXT NOT NULL DEFAULT ''"),
    ("decision_reason", "TEXT NOT NULL DEFAULT ''"),
)


class TrialLedger:
    """Persistent SQLite Experiment Ledger for hypotheses, simulations, and pyramid coverage."""

    def __init__(self, path: Path = DEFAULT_TRIAL_DB) -> None:
        self.path = path
        self._lock = threading.RLock()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=30.0, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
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
        existing = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(simulation_trials)").fetchall()
        }
        for column_name, column_def in _TRIAL_EXTRA_COLUMNS:
            if column_name not in existing:
                connection.execute(
                    f"ALTER TABLE simulation_trials ADD COLUMN {column_name} {column_def}"
                )

        connection.execute(
            """CREATE TABLE IF NOT EXISTS hypotheses (
                hypothesis_id TEXT PRIMARY KEY,
                theme TEXT NOT NULL,
                region TEXT NOT NULL DEFAULT 'USA',
                delay INTEGER NOT NULL DEFAULT 1,
                category_target TEXT NOT NULL DEFAULT 'Regular',
                dataset_category TEXT NOT NULL DEFAULT '',
                hypothesis TEXT NOT NULL,
                inefficiency TEXT NOT NULL DEFAULT '',
                counterparty TEXT NOT NULL DEFAULT '',
                horizon TEXT NOT NULL DEFAULT '',
                expected_sign TEXT NOT NULL DEFAULT '',
                failure_conditions TEXT NOT NULL DEFAULT '',
                falsification_test TEXT NOT NULL DEFAULT '',
                fields_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'PROPOSED',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )"""
        )
        existing_hyp = {
            row["name"] for row in connection.execute("PRAGMA table_info(hypotheses)").fetchall()
        }
        for column_name, column_def in _HYPOTHESIS_EXTRA_COLUMNS:
            if column_name not in existing_hyp:
                connection.execute(f"ALTER TABLE hypotheses ADD COLUMN {column_name} {column_def}")
        connection.execute(
            """CREATE TABLE IF NOT EXISTS pyramid_coverage (
                region TEXT NOT NULL,
                delay INTEGER NOT NULL,
                dataset_category TEXT NOT NULL,
                draft_count INTEGER NOT NULL DEFAULT 0,
                confirmed_count INTEGER NOT NULL DEFAULT 0,
                passed_count INTEGER NOT NULL DEFAULT 0,
                rejected_count INTEGER NOT NULL DEFAULT 0,
                last_tested_at TEXT NOT NULL,
                PRIMARY KEY (region, delay, dataset_category)
            )"""
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_trials_family_region "
            "ON simulation_trials(family_id, region)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_trials_hypothesis ON simulation_trials(hypothesis_id)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_trials_cat_region "
            "ON simulation_trials(dataset_category, region)"
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS research_families (
                family_id TEXT PRIMARY KEY,
                factor_family TEXT NOT NULL DEFAULT '',
                description TEXT NOT NULL DEFAULT '',
                canonical_mechanism TEXT NOT NULL DEFAULT '',
                region TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS research_memory (
                memory_id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_type TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                family_id TEXT NOT NULL DEFAULT '',
                hypothesis_id TEXT NOT NULL DEFAULT '',
                dataset_category TEXT NOT NULL DEFAULT '',
                region TEXT NOT NULL DEFAULT '',
                tags TEXT NOT NULL DEFAULT '',
                evidence_provenance TEXT NOT NULL DEFAULT '',
                confidence TEXT NOT NULL DEFAULT 'OBSERVED',
                created_at TEXT NOT NULL
            )"""
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_type_family "
            "ON research_memory(memory_type, family_id)"
        )
        try:
            connection.execute(
                """CREATE VIRTUAL TABLE IF NOT EXISTS research_memory_fts USING fts5(
                    title, content, tags, family_id, dataset_category,
                    content='research_memory', content_rowid='memory_id'
                )"""
            )
        except sqlite3.OperationalError:
            pass
        connection.commit()
        return connection

    @staticmethod
    def new_session_id() -> str:
        return str(uuid4())

    def counts(self, session_id: str) -> tuple[int, int]:
        local_day = datetime.now(LOCAL_TIMEZONE).date().isoformat()
        with self._lock, self._connect() as connection:
            session_count = connection.execute(
                "SELECT COUNT(*) FROM simulation_trials "
                "WHERE session_id = ? AND status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')",
                (session_id,),
            ).fetchone()[0]
            daily_count = connection.execute(
                "SELECT COUNT(*) FROM simulation_trials "
                "WHERE local_day = ? AND status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')",
                (local_day,),
            ).fetchone()[0]
        return int(session_count), int(daily_count)

    def count_trials_for_theme_or_category(
        self, *, dataset_category: str = "", region: str = "USA"
    ) -> int:
        with self._lock, self._connect() as connection:
            if dataset_category:
                row = connection.execute(
                    "SELECT COUNT(*) FROM simulation_trials "
                    "WHERE dataset_category = ? AND region = ? "
                    "AND status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')",
                    (dataset_category, region),
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT COUNT(*) FROM simulation_trials "
                    "WHERE status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')"
                ).fetchone()
        return int(row[0]) if row else 0

    def count_family_trials(
        self,
        *,
        family_id: str = "",
        dataset_category: str = "",
        region: str = "USA",
    ) -> int:
        """Count distinct logical trials across sessions for a hypothesis/economic family."""
        with self._lock, self._connect() as connection:
            if family_id:
                row = connection.execute(
                    "SELECT COUNT(*) FROM simulation_trials "
                    "WHERE family_id = ? AND region = ? "
                    "AND status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')",
                    (family_id, region),
                ).fetchone()
                return int(row[0]) if row else 0
            if dataset_category:
                row = connection.execute(
                    "SELECT COUNT(*) FROM simulation_trials "
                    "WHERE dataset_category = ? AND region = ? "
                    "AND status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')",
                    (dataset_category, region),
                ).fetchone()
                return int(row[0]) if row else 0
            row = connection.execute(
                "SELECT COUNT(*) FROM simulation_trials "
                "WHERE status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')"
            ).fetchone()
        return int(row[0]) if row else 0

    def upsert_hypothesis(
        self,
        *,
        hypothesis_id: str,
        theme: str,
        region: str = "USA",
        delay: int = 1,
        category_target: str = "Regular",
        dataset_category: str = "",
        hypothesis: str,
        inefficiency: str = "",
        counterparty: str = "",
        horizon: str = "",
        expected_sign: str = "",
        failure_conditions: str = "",
        falsification_test: str = "",
        fields: list[str] | None = None,
        status: str = "PROPOSED",
        family_id: str = "",
        baseline_trial_id: int | None = None,
        controlled_modification: str = "",
        observed_outcome: str = "",
        decision_reason: str = "",
    ) -> None:
        now = datetime.now(LOCAL_TIMEZONE).isoformat()
        with self._lock, self._connect() as connection:
            existing = connection.execute(
                "SELECT created_at, family_id, baseline_trial_id FROM hypotheses "
                "WHERE hypothesis_id = ?",
                (hypothesis_id,),
            ).fetchone()
            created_at = existing["created_at"] if existing else now
            eff_family_id = family_id or (existing["family_id"] if existing else "")
            eff_baseline = (
                baseline_trial_id
                if baseline_trial_id is not None
                else (existing["baseline_trial_id"] if existing else None)
            )
            connection.execute(
                """INSERT OR REPLACE INTO hypotheses (
                    hypothesis_id, theme, region, delay, category_target, dataset_category,
                    hypothesis, inefficiency, counterparty, horizon, expected_sign,
                    failure_conditions, falsification_test, fields_json, status,
                    family_id, baseline_trial_id, controlled_modification,
                    observed_outcome, decision_reason, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    hypothesis_id,
                    theme,
                    region,
                    delay,
                    category_target,
                    dataset_category,
                    hypothesis,
                    inefficiency,
                    counterparty,
                    horizon,
                    expected_sign,
                    failure_conditions,
                    falsification_test,
                    json.dumps(fields or []),
                    status,
                    eff_family_id,
                    eff_baseline,
                    controlled_modification,
                    observed_outcome,
                    decision_reason,
                    created_at,
                    now,
                ),
            )

    def update_hypothesis_status(self, hypothesis_id: str, status: str) -> None:
        now = datetime.now(LOCAL_TIMEZONE).isoformat()
        with self._lock, self._connect() as connection:
            connection.execute(
                "UPDATE hypotheses SET status = ?, updated_at = ? WHERE hypothesis_id = ?",
                (status, now, hypothesis_id),
            )

    def start_trial(
        self,
        *,
        session_id: str,
        hypothesis_id: str,
        session_budget: int,
        daily_cap: int,
        hypothesis_cap: int,
        parent_trial_id: int | None = None,
        baseline_trial_id: int | None = None,
        family_id: str = "",
        iteration: int = 1,
        expression: str = "",
        settings: dict[str, Any] | None = None,
        config_hash: str = "",
        config_json: str = "{}",
        region: str = "USA",
        delay: int = 1,
        universe: str = "TOP3000",
        dataset_category: str = "",
    ) -> int:
        now = datetime.now(LOCAL_TIMEZONE)
        local_day = now.date().isoformat()
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            session_count = connection.execute(
                "SELECT COUNT(*) FROM simulation_trials "
                "WHERE session_id = ? AND status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')",
                (session_id,),
            ).fetchone()[0]
            if int(session_count) >= session_budget:
                raise BudgetExceeded("Session simulation budget is exhausted.")
            daily_count = connection.execute(
                "SELECT COUNT(*) FROM simulation_trials "
                "WHERE local_day = ? AND status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')",
                (local_day,),
            ).fetchone()[0]
            if int(daily_count) >= daily_cap:
                raise BudgetExceeded("Daily simulation cap is exhausted.")
            hypothesis_count = connection.execute(
                "SELECT COUNT(*) FROM simulation_trials "
                "WHERE hypothesis_id = ? AND status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')",
                (hypothesis_id,),
            ).fetchone()[0]
            if int(hypothesis_count) >= hypothesis_cap:
                raise BudgetExceeded("Simulation limit for this hypothesis is exhausted.")
            cursor = connection.execute(
                """INSERT INTO simulation_trials (
                    session_id, local_day, hypothesis_id, parent_trial_id, baseline_trial_id,
                    family_id, iteration, expression, settings_json, config_hash, config_json,
                    region, delay, universe, dataset_category, status,
                    logical_attempts, http_attempts, platform_accepted, manual_submission_status,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    session_id,
                    local_day,
                    hypothesis_id,
                    parent_trial_id,
                    baseline_trial_id,
                    family_id,
                    iteration,
                    expression,
                    json.dumps(settings or {}, ensure_ascii=False, sort_keys=True),
                    config_hash,
                    config_json,
                    region,
                    delay,
                    universe,
                    dataset_category,
                    "IN_PROGRESS",
                    1,
                    0,
                    0,
                    ManualSubmissionStatus.UNSUBMITTED.value,
                    now.isoformat(),
                ),
            )
            return int(cursor.lastrowid)

    def reuse_trial_for_fallback(
        self,
        trial_id: int,
        *,
        expression: str | None = None,
        settings: dict[str, Any] | None = None,
    ) -> None:
        """Reset an existing logical trial after batch HTTP 400 fallback without double-booking."""
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """UPDATE simulation_trials
                SET status = 'IN_PROGRESS',
                    simulation_id = NULL,
                    alpha_id = NULL,
                    error_detail = '',
                    expression = COALESCE(?, expression),
                    settings_json = COALESCE(?, settings_json)
                WHERE trial_id = ?""",
                (
                    expression,
                    (
                        json.dumps(settings, ensure_ascii=False, sort_keys=True)
                        if settings is not None
                        else None
                    ),
                    trial_id,
                ),
            )

    def record_http_attempt(
        self,
        trial_id: int,
        *,
        accepted: bool = False,
        simulation_id: str | None = None,
    ) -> None:
        """Track an HTTP submission attempt separately from logical experiment count."""
        with self._lock, self._connect() as connection:
            connection.execute(
                """UPDATE simulation_trials
                SET http_attempts = COALESCE(http_attempts, 0) + 1,
                    platform_accepted = CASE
                        WHEN ? THEN 1
                        ELSE COALESCE(platform_accepted, 0)
                    END,
                    simulation_id = COALESCE(?, simulation_id)
                WHERE trial_id = ?""",
                (1 if accepted else 0, simulation_id, trial_id),
            )

    def record_simulation_id(self, trial_id: int, simulation_id: str) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                "UPDATE simulation_trials SET simulation_id = ? WHERE trial_id = ?",
                (simulation_id, trial_id),
            )

    def finish_trial(
        self,
        trial_id: int,
        *,
        status: str,
        alpha_id: str | None,
        result: dict[str, Any],
        simulation_id: str | None = None,
        error_detail: str = "",
        failure_category: str = "",
        infrastructure_status: str = "",
    ) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """UPDATE simulation_trials
                SET status = ?, alpha_id = ?, result_json = ?,
                    simulation_id = COALESCE(?, simulation_id),
                    error_detail = CASE WHEN ? != '' THEN ? ELSE error_detail END,
                    failure_category = CASE WHEN ? != '' THEN ? ELSE failure_category END,
                    infrastructure_status = CASE
                        WHEN ? != '' THEN ? ELSE infrastructure_status
                    END
                WHERE trial_id = ?""",
                (
                    status,
                    alpha_id,
                    json.dumps(result, ensure_ascii=False, default=str),
                    simulation_id,
                    error_detail,
                    error_detail,
                    failure_category,
                    failure_category,
                    infrastructure_status,
                    infrastructure_status,
                    trial_id,
                ),
            )

    def record_evaluation(
        self,
        trial_id: int,
        *,
        metrics: dict[str, float | None],
        is_eligible: bool,
        pyramid_tier: str,
        decision: str,
        diagnosis: str,
        region: str = "USA",
        delay: int = 1,
        dataset_category: str = "",
        completeness: str = "",
        diagnostics_json: str = "{}",
        manual_submission_status: str | None = None,
        infrastructure_status: str = "",
        eligibility_status: str = "",
        config_hash: str | None = None,
        config_json: str | None = None,
    ) -> None:
        now = datetime.now(LOCAL_TIMEZONE).isoformat()
        canonical_decision = normalize_decision(decision).value
        eff_elig = eligibility_status or ("ELIGIBLE" if is_eligible else "INELIGIBLE")
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """UPDATE simulation_trials
                SET sharpe = ?, fitness = ?, turnover = ?, returns = ?, margin = ?,
                    drawdown = ?, sub_universe_sharpe = ?, recent_sharpe = ?,
                    self_correlation = ?, production_correlation = ?,
                    is_eligible = ?, pyramid_tier = ?, decision = ?, diagnosis = ?,
                    completeness = CASE WHEN ? != '' THEN ? ELSE completeness END,
                    diagnostics_json = CASE WHEN ? != '{}' THEN ? ELSE diagnostics_json END,
                    manual_submission_status = COALESCE(?, manual_submission_status),
                    infrastructure_status = CASE
                        WHEN ? != '' THEN ? ELSE infrastructure_status
                    END,
                    eligibility_status = ?,
                    config_hash = COALESCE(?, config_hash),
                    config_json = COALESCE(?, config_json)
                WHERE trial_id = ?""",
                (
                    metrics.get("sharpe"),
                    metrics.get("fitness"),
                    metrics.get("turnover"),
                    metrics.get("returns"),
                    metrics.get("margin"),
                    metrics.get("drawdown"),
                    metrics.get("sub_universe_sharpe"),
                    metrics.get("recent_sharpe"),
                    metrics.get("self_correlation"),
                    metrics.get("production_correlation"),
                    int(is_eligible),
                    pyramid_tier,
                    canonical_decision,
                    diagnosis,
                    completeness,
                    completeness,
                    diagnostics_json,
                    diagnostics_json,
                    manual_submission_status,
                    infrastructure_status,
                    infrastructure_status,
                    eff_elig,
                    config_hash,
                    config_json,
                    trial_id,
                ),
            )
            if dataset_category:
                self._rebuild_pyramid_row_from_trials(
                    connection,
                    region=region,
                    delay=delay,
                    dataset_category=dataset_category,
                    now=now,
                )

    def _rebuild_pyramid_row_from_trials(
        self,
        connection: sqlite3.Connection,
        *,
        region: str,
        delay: int,
        dataset_category: str,
        now: str,
    ) -> None:
        rows = connection.execute(
            """SELECT pyramid_tier, decision
            FROM simulation_trials
            WHERE region = ? AND delay = ? AND dataset_category = ?
              AND decision != ''
              AND status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')""",
            (region, delay, dataset_category),
        ).fetchall()
        draft = 0
        conf = 0
        pass_cnt = 0
        rej_cnt = 0
        for row in rows:
            if row["pyramid_tier"] == "confirmed":
                conf += 1
            else:
                draft += 1
            if is_promoted_decision(row["decision"]):
                pass_cnt += 1
            else:
                rej_cnt += 1
        if not rows:
            connection.execute(
                "DELETE FROM pyramid_coverage "
                "WHERE region = ? AND delay = ? AND dataset_category = ?",
                (region, delay, dataset_category),
            )
            return
        connection.execute(
            """INSERT OR REPLACE INTO pyramid_coverage (
                region, delay, dataset_category, draft_count, confirmed_count,
                passed_count, rejected_count, last_tested_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (region, delay, dataset_category, draft, conf, pass_cnt, rej_cnt, now),
        )

    def reconcile_pyramid_coverage(
        self, *, dry_run: bool = False, backup_dir: Path | None = None
    ) -> dict[str, Any]:
        """Rebuild pyramid_coverage from trial-level records, backing up DB first."""
        now = datetime.now(LOCAL_TIMEZONE).isoformat()
        backup_path: str | None = None
        with self._lock:
            if not dry_run and self.path.exists():
                target_dir = backup_dir or self.path.parent
                target_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now(LOCAL_TIMEZONE).strftime("%Y%m%d_%H%M%S")
                backup_file = target_dir / f"{self.path.name}.{stamp}.bak"
                shutil.copy2(self.path, backup_file)
                backup_path = str(backup_file)
            with self._connect() as connection:
                before = [
                    dict(row)
                    for row in connection.execute(
                        "SELECT * FROM pyramid_coverage ORDER BY region, delay, dataset_category"
                    ).fetchall()
                ]
                groups = connection.execute(
                    """SELECT DISTINCT region, delay, dataset_category
                    FROM simulation_trials
                    WHERE dataset_category != '' AND decision != ''
                      AND status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')
                    ORDER BY region, delay, dataset_category"""
                ).fetchall()
                rebuilt: list[dict[str, Any]] = []
                for grp in groups:
                    rows = connection.execute(
                        """SELECT pyramid_tier, decision
                        FROM simulation_trials
                        WHERE region = ? AND delay = ? AND dataset_category = ?
                          AND decision != ''
                          AND status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')""",
                        (grp["region"], grp["delay"], grp["dataset_category"]),
                    ).fetchall()
                    draft = sum(1 for r in rows if r["pyramid_tier"] != "confirmed")
                    conf = sum(1 for r in rows if r["pyramid_tier"] == "confirmed")
                    passed = sum(1 for r in rows if is_promoted_decision(r["decision"]))
                    rejected = len(rows) - passed
                    rebuilt.append(
                        {
                            "region": grp["region"],
                            "delay": int(grp["delay"]),
                            "dataset_category": grp["dataset_category"],
                            "draft_count": draft,
                            "confirmed_count": conf,
                            "passed_count": passed,
                            "rejected_count": rejected,
                            "last_tested_at": now,
                        }
                    )
                if not dry_run:
                    connection.execute("BEGIN IMMEDIATE")
                    connection.execute("DELETE FROM pyramid_coverage")
                    for entry in rebuilt:
                        connection.execute(
                            """INSERT INTO pyramid_coverage (
                                region, delay, dataset_category, draft_count, confirmed_count,
                                passed_count, rejected_count, last_tested_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                            (
                                entry["region"],
                                entry["delay"],
                                entry["dataset_category"],
                                entry["draft_count"],
                                entry["confirmed_count"],
                                entry["passed_count"],
                                entry["rejected_count"],
                                entry["last_tested_at"],
                            ),
                        )
                    connection.commit()
        return {
            "dry_run": dry_run,
            "backup_path": backup_path,
            "before": before,
            "after": rebuilt,
            "groups_reconciled": len(rebuilt),
        }

    def pyramid_coverage(
        self, *, region: str | None = None, delay: int | None = None
    ) -> list[dict[str, Any]]:
        with self._lock, self._connect() as connection:
            clauses: list[str] = []
            params: list[Any] = []
            if region is not None:
                clauses.append("region = ?")
                params.append(region)
            if delay is not None:
                clauses.append("delay = ?")
                params.append(delay)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = connection.execute(
                f"SELECT * FROM pyramid_coverage {where} ORDER BY region, delay, dataset_category",
                params,
            ).fetchall()
            return [dict(row) for row in rows]

    def list_hypotheses(self, *, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM hypotheses ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    def recent_trials(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """SELECT trial_id, session_id, local_day, hypothesis_id, parent_trial_id,
                          baseline_trial_id, family_id, iteration, expression, config_hash,
                          region, delay, universe, dataset_category,
                          simulation_id, alpha_id, status, sharpe, fitness, turnover, returns,
                          margin, drawdown, sub_universe_sharpe, recent_sharpe,
                          self_correlation, production_correlation, is_eligible, pyramid_tier,
                          decision, completeness, diagnosis, diagnostics_json,
                          logical_attempts, http_attempts, platform_accepted,
                          manual_submission_status, failure_category, infrastructure_status,
                          eligibility_status, error_detail, created_at
                   FROM simulation_trials
                   ORDER BY trial_id DESC
                   LIMIT ?""",
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    def pending_trials(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """SELECT trial_id, session_id, hypothesis_id, simulation_id, expression, created_at
                   FROM simulation_trials
                   WHERE status = 'IN_PROGRESS' AND simulation_id IS NOT NULL
                   ORDER BY trial_id ASC"""
            ).fetchall()
            return [dict(row) for row in rows]

    def export_sanitized_summary(self, *, limit: int = 200) -> dict[str, Any]:
        """Return sanitized ledger snapshot suitable for version control or CI artifacts."""
        return {
            "exported_at": datetime.now(LOCAL_TIMEZONE).isoformat(),
            "pyramid_coverage": self.pyramid_coverage(),
            "hypotheses": self.list_hypotheses(limit=limit),
            "recent_trials": self.recent_trials(limit=limit),
        }

    def write_ledger_artifacts(self, output_dir: Path = Path("ledger")) -> dict[str, Path]:
        """Write sanitized JSON/Markdown ledger snapshots for human review and GitHub sync."""
        output_dir.mkdir(parents=True, exist_ok=True)
        summary = self.export_sanitized_summary()
        json_path = output_dir / "experiments_summary.json"
        json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

        pyramid_lines = [
            "# Pyramid Coverage (Draft vs Confirmed)",
            "",
            (
                "| Region | Delay | Dataset Category | Draft | Confirmed | "
                "Passed | Rejected | Last Tested |"
            ),
            "|---|---:|---|---:|---:|---:|---:|---|",
        ]
        for row in summary["pyramid_coverage"]:
            pyramid_lines.append(
                f"| {row['region']} | {row['delay']} | {row['dataset_category']} | "
                f"{row['draft_count']} | {row['confirmed_count']} | "
                f"{row['passed_count']} | {row['rejected_count']} | {row['last_tested_at']} |"
            )
        if not summary["pyramid_coverage"]:
            pyramid_lines.append("| - | - | No trials recorded yet | 0 | 0 | 0 | 0 | - |")
        pyramid_path = output_dir / "pyramid_coverage.md"
        pyramid_path.write_text("\n".join(pyramid_lines) + "\n", encoding="utf-8")

        hyp_lines = [
            "# Hypothesis Library",
            "",
            (
                "| Hypothesis ID | Category | Theme | Hypothesis | Expected Sign | "
                "Horizon | Status | Falsification Test |"
            ),
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in summary["hypotheses"]:
            hyp_text = str(row["hypothesis"] or "-").replace("|", "\\|")[:120]
            hyp_lines.append(
                f"| {row['hypothesis_id'][:8]} | {row['dataset_category'] or '-'} | "
                f"{row['theme']} | {hyp_text} | {row['expected_sign'] or '-'} | "
                f"{row['horizon'] or '-'} | {row['status']} | "
                f"{(row['falsification_test'] or '-')[:80]} |"
            )
        if not summary["hypotheses"]:
            hyp_lines.append("| - | - | No hypotheses logged yet | - | - | - | - | - |")
        hyp_path = output_dir / "hypothesis_library.md"
        hyp_path.write_text("\n".join(hyp_lines) + "\n", encoding="utf-8")

        return {
            "summary_json": json_path,
            "pyramid_md": pyramid_path,
            "hypotheses_md": hyp_path,
        }

    def register_research_family(
        self,
        family_id: str,
        *,
        factor_family: str = "",
        description: str = "",
        canonical_mechanism: str = "",
        region: str = "",
    ) -> None:
        """Persist or update a canonical economic research family in the registry."""
        now = datetime.now(LOCAL_TIMEZONE).isoformat()
        with self._lock, self._connect() as connection:
            existing = connection.execute(
                "SELECT created_at FROM research_families WHERE family_id = ?",
                (family_id,),
            ).fetchone()
            created = existing["created_at"] if existing else now
            connection.execute(
                """INSERT OR REPLACE INTO research_families (
                    family_id, factor_family, description, canonical_mechanism,
                    region, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    family_id,
                    factor_family,
                    description,
                    canonical_mechanism,
                    region,
                    created,
                    now,
                ),
            )

    def get_research_family(self, family_id: str) -> dict[str, Any] | None:
        """Fetch a registered research family by ID."""
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM research_families WHERE family_id = ?",
                (family_id,),
            ).fetchone()
            return dict(row) if row else None

    def record_research_memory(
        self,
        *,
        memory_type: str,
        title: str,
        content: str,
        family_id: str = "",
        hypothesis_id: str = "",
        dataset_category: str = "",
        region: str = "",
        tags: str = "",
        evidence_provenance: str = "",
        confidence: str = "OBSERVED",
    ) -> int:
        """Persist a structured research memory entry with provenance and FTS indexing."""
        now = datetime.now(LOCAL_TIMEZONE).isoformat()
        with self._lock, self._connect() as connection:
            cur = connection.execute(
                """INSERT INTO research_memory (
                    memory_type, title, content, family_id, hypothesis_id,
                    dataset_category, region, tags, evidence_provenance,
                    confidence, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    memory_type.upper(),
                    title,
                    content,
                    family_id,
                    hypothesis_id,
                    dataset_category,
                    region,
                    tags,
                    evidence_provenance,
                    confidence.upper(),
                    now,
                ),
            )
            mem_id = int(cur.lastrowid)
            try:
                connection.execute(
                    """INSERT INTO research_memory_fts (
                        rowid, title, content, tags, family_id, dataset_category
                    ) VALUES (?, ?, ?, ?, ?, ?)""",
                    (mem_id, title, content, tags, family_id, dataset_category),
                )
            except sqlite3.OperationalError:
                pass
            return mem_id

    def query_research_memory(
        self,
        query: str = "",
        *,
        memory_type: str | None = None,
        family_id: str | None = None,
        dataset_category: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant historical research memory using FTS5 or indexed filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if memory_type:
            clauses.append("rm.memory_type = ?")
            params.append(memory_type.upper())
        if family_id:
            clauses.append("rm.family_id = ?")
            params.append(family_id)
        if dataset_category:
            clauses.append("rm.dataset_category = ?")
            params.append(dataset_category)

        with self._lock, self._connect() as connection:
            if query.strip():
                tokens = [t for t in query.strip().split() if t.isalnum()]
                fts_q = " OR ".join(tokens) if tokens else ""
                if fts_q:
                    try:
                        where_sql = (" AND " + " AND ".join(clauses)) if clauses else ""
                        rows = connection.execute(
                            f"""SELECT rm.* FROM research_memory rm
                            JOIN research_memory_fts fts ON rm.memory_id = fts.rowid
                            WHERE research_memory_fts MATCH ?{where_sql}
                            ORDER BY rm.memory_id DESC LIMIT ?""",
                            [fts_q, *params, limit],
                        ).fetchall()
                        return [dict(r) for r in rows]
                    except sqlite3.OperationalError:
                        pass
                like = f"%{query.strip()}%"
                clauses.append("(rm.title LIKE ? OR rm.content LIKE ? OR rm.tags LIKE ?)")
                params.extend([like, like, like])

            where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = connection.execute(
                f"SELECT rm.* FROM research_memory rm {where_sql} "
                "ORDER BY rm.memory_id DESC LIMIT ?",
                [*params, limit],
            ).fetchall()
            return [dict(r) for r in rows]

    def pre_investigation_brief(
        self,
        topic: str,
        *,
        family_id: str = "",
        dataset_category: str = "",
        region: str = "USA",
    ) -> dict[str, Any]:
        """Answer the 6 pre-investigation questions from persistent SQLite history."""
        memories = self.query_research_memory(
            topic,
            family_id=family_id or None,
            dataset_category=dataset_category or None,
            limit=10,
        )
        with self._lock, self._connect() as connection:
            if family_id:
                trials = connection.execute(
                    """SELECT trial_id, hypothesis_id, expression, decision, completeness,
                              sharpe, fitness, turnover, production_correlation,
                              failure_category, diagnosis
                       FROM simulation_trials
                       WHERE family_id = ? AND region = ?
                         AND status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')
                       ORDER BY trial_id DESC LIMIT 20""",
                    (family_id, region),
                ).fetchall()
            elif dataset_category:
                trials = connection.execute(
                    """SELECT trial_id, hypothesis_id, expression, decision, completeness,
                              sharpe, fitness, turnover, production_correlation,
                              failure_category, diagnosis
                       FROM simulation_trials
                       WHERE dataset_category = ? AND region = ?
                         AND status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')
                       ORDER BY trial_id DESC LIMIT 20""",
                    (dataset_category, region),
                ).fetchall()
            else:
                trials = []
        trial_dicts = [dict(t) for t in trials]
        promoted = sum(1 for t in trial_dicts if is_promoted_decision(t.get("decision")))
        incomplete = sum(1 for t in trial_dicts if t.get("completeness") == "INCOMPLETE_DATA")
        corr_stops = sum(1 for t in trial_dicts if t.get("decision") == "STOP_CORR")
        failures = [
            t.get("failure_category") or t.get("decision")
            for t in trial_dicts
            if not is_promoted_decision(t.get("decision"))
        ]
        return {
            "already_investigated": bool(trial_dicts or memories),
            "prior_trial_count": len(trial_dicts),
            "prior_promoted_count": promoted,
            "prior_corr_stop_count": corr_stops,
            "prior_incomplete_count": incomplete,
            "common_failures": failures[:5],
            "matching_memories": memories[:5],
            "missing_evidence_count": incomplete,
            "recommendation": (
                "NOVEL_INVESTIGATION"
                if not trial_dicts and not memories
                else "CHECK_PRIOR_FINDINGS_BEFORE_SIMULATING"
            ),
        }
