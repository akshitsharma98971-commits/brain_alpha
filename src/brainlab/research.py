"""Bounded idea-to-evaluation research loop; all finalists remain unsubmitted."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import requests

from brainlab.audit import _recordset_links, _request_optional, _yearly_records
from brainlab.catalog import CatalogStore
from brainlab.llm import AlphaIdea, SanitizedResearchContext
from brainlab.simulator import BudgetExceeded, StopRequested
from brainlab.validation import evaluate_gates, load_thresholds, validate_idea

DEFAULT_REPORT_DIR = Path("reports/candidates")


def _number(payload: object, names: set[str]) -> float | None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            normalized = re.sub(r"[^a-z]", "", str(key).lower())
            if normalized in names:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    pass
        for value in payload.values():
            found = _number(value, names)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = _number(value, names)
            if found is not None:
                return found
    return None


def _platform_check(payload: object, check_name: str) -> bool | None:
    """Read an explicit pass/fail value, never infer a pass from missing details."""
    expected = re.sub(r"[^a-z]", "", check_name.lower())
    if isinstance(payload, dict):
        for key, value in payload.items():
            normalized = re.sub(r"[^a-z]", "", str(key).lower())
            if normalized == expected:
                if isinstance(value, bool):
                    return value
                if isinstance(value, dict):
                    for state_key in ("passed", "pass", "isPassed", "result"):
                        state = value.get(state_key)
                        if isinstance(state, bool):
                            return state
                        if isinstance(state, str):
                            state = state.lower()
                            if state in {"pass", "passed", "true", "ok"}:
                                return True
                            if state in {"fail", "failed", "false", "error"}:
                                return False
                if isinstance(value, str):
                    state = value.lower()
                    if state in {"pass", "passed", "true", "ok"}:
                        return True
                    if state in {"fail", "failed", "false", "error"}:
                        return False
            found = _platform_check(value, check_name)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = _platform_check(value, check_name)
            if found is not None:
                return found
    return None


def _response_json(client: Any, path: str) -> dict[str, Any]:
    try:
        payload = _request_optional(client, path)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code in (403, 404, 422):
            return {}
        raise
    return payload or {}


def _evaluation_data(
    client: Any, alpha_id: str
) -> tuple[dict[str, float | None], dict[str, bool | None], list[dict[str, Any]]]:
    detail = _response_json(client, f"/alphas/{alpha_id}")
    check = _response_json(client, f"/alphas/{alpha_id}/check")
    self_corr = _response_json(client, f"/alphas/{alpha_id}/correlations/self")
    prod_corr = _response_json(client, f"/alphas/{alpha_id}/correlations/prod")
    combined = {"detail": detail, "check": check}
    yearly: list[dict[str, Any]] = []
    for link in _recordset_links(detail):
        recordset = _request_optional(client, link)
        if recordset:
            yearly.extend(_yearly_records(recordset))
    yearly_pnl = [row["pnl"] for row in yearly]
    yearly_share = None
    total_yearly_pnl = sum(yearly_pnl)
    if yearly_pnl and total_yearly_pnl > 0:
        yearly_share = max(yearly_pnl) / total_yearly_pnl
    metrics: dict[str, float | None] = {
        "sharpe": _number(combined, {"sharpe", "sharperatio"}),
        "fitness": _number(combined, {"fitness"}),
        "turnover": _number(combined, {"turnover"}),
        "returns": _number(combined, {"returns", "annualizedreturns"}),
        "margin": _number(combined, {"margin"}),
        "drawdown": _number(combined, {"drawdown", "maxdrawdown"}),
        "long_count": _number(combined, {"longcount", "longpositioncount"}),
        "short_count": _number(combined, {"shortcount", "shortpositioncount"}),
        "self_correlation": _number(self_corr, {"correlation", "value"}),
        "production_correlation": _number(prod_corr, {"correlation", "value"}),
        "max_single_year_pnl_share": yearly_share,
        "sub_universe_sharpe": _number(check, {"subuniversesharpe", "subuniversesharperatio"}),
    }
    platform_checks = {
        name: _platform_check(check, name)
        for name in ("sub_universe_sharpe_check", "is_ladder_check", "concentrated_weight_check")
    }
    return metrics, platform_checks, yearly


def build_context(
    catalog: CatalogStore,
    theme: str,
    *,
    used_field_ids: list[str],
    used_dataset_ids: list[str] | None = None,
) -> SanitizedResearchContext:
    """Select field metadata locally; no raw values or credentials enter the LLM context."""
    theme_terms = list(dict.fromkeys(re.findall(r"[a-z0-9]+", theme.casefold())))
    search_terms = [theme, *theme_terms]
    fields_by_id: dict[str, dict[str, Any]] = {}
    for term in search_terms:
        if len(term.strip()) < 3:
            continue
        for row in catalog.search_fields(term, limit=100):
            fields_by_id.setdefault(row["id"], row)
    fields = list(fields_by_id.values())
    if not fields:
        fields = catalog.search_fields("", limit=100)
    term_set = set(theme_terms)

    def relevance(row: dict[str, Any]) -> tuple[int, float, str]:
        text = " ".join(
            str(row.get(key, ""))
            for key in ("id", "dataset_id", "category", "subcategory", "description")
        ).casefold().replace("_", " ")
        matched = sum(term in set(re.findall(r"[a-z0-9]+", text)) for term in term_set)
        coverage = float(row["coverage"]) if row.get("coverage") is not None else -1.0
        return matched, coverage, str(row["id"])

    fields.sort(key=relevance, reverse=True)
    fields = fields[:100]
    used_families = set(used_dataset_ids or [])
    if used_families:
        fields = [row for row in fields if row["dataset_id"] not in used_families]
    if not fields:
        raise ValueError("The local catalog has no fields. Run 'brainlab catalog sync' first.")
    operators = catalog.search_operators(limit=300)
    if not operators:
        raise ValueError("The local catalog has no operators. Run 'brainlab catalog sync' first.")
    context_fields = [
        {
            "id": row["id"],
            "dataset": row["dataset_id"],
            "category": row["category"],
            "subcategory": row["subcategory"],
            "type": row["data_type"],
            "coverage": row["coverage"],
            "description": row["description"],
        }
        for row in fields
    ]
    payload = {
        "theme": theme,
        "catalog_fields": context_fields,
        "operator_catalog": operators,
        "used_field_ids": used_field_ids,
        "alpha_metrics": [],
        "journal_summaries": [],
    }
    return SanitizedResearchContext.model_validate(payload)


class ResearchRunner:
    def __init__(
        self,
        *,
        catalog: CatalogStore,
        generator: Callable[[SanitizedResearchContext], AlphaIdea],
        simulator: Any,
        brain_client: Any,
        report_dir: Path = DEFAULT_REPORT_DIR,
        thresholds: dict[str, Any] | None = None,
    ) -> None:
        self.catalog = catalog
        self.generator = generator
        self.simulator = simulator
        self.brain_client = brain_client
        self.report_dir = report_dir
        self.thresholds = thresholds or load_thresholds()

    def run(
        self,
        theme: str,
        *,
        session_id: str,
        session_budget: int,
        daily_cap: int,
        dry_run: bool = False,
        offline: bool = False,
    ) -> list[dict[str, Any]]:
        if not theme.strip() or len(theme) > 200:
            raise ValueError("Theme must contain 1 to 200 characters.")
        config = self.thresholds["search"]
        max_ideas = int(config["max_ideas_per_theme"])
        hypothesis_cap = int(config["max_simulations_per_hypothesis"])
        maximum_finalists = int(config["max_finalists"])
        used_ids: set[str] = set()
        used_families: set[str] = set()
        candidates: list[dict[str, Any]] = []

        for _ in range(max_ideas):
            context = build_context(
                self.catalog,
                theme,
                used_field_ids=sorted(used_ids),
                used_dataset_ids=sorted(used_families),
            )
            idea = self.generator(context)
            used_ids.update(idea.fields)
            catalog_families = {
                row.field_id: row.dataset
                for row in context.catalog_fields
            }
            used_families.update(
                catalog_families[field_id]
                for field_id in idea.fields
                if catalog_families.get(field_id)
            )
            validation = validate_idea(idea, context, self.thresholds)
            candidate: dict[str, Any] = {
                "candidate_id": str(uuid4()),
                "created_at": datetime.now(UTC).isoformat(),
                "theme": theme,
                "hypothesis": idea.hypothesis,
                "inefficiency": idea.inefficiency,
                "counterparty": idea.counterparty,
                "why_not_a_clone": idea.why_not_a_clone,
                "expression": idea.expression,
                "fields": idea.fields,
                "category": idea.category_target,
                "settings": idea.settings.model_dump(by_alias=True),
                "undiscovered_settings": {
                    "test_period": "N/A until the account's accepted key and format are discovered",
                    "max_trade_or_weight_cap": (
                        "N/A if the selected region/universe does not expose it"
                    ),
                },
                "validation": {
                    "passed": validation.passed,
                    "issues": [issue.__dict__ for issue in validation.issues],
                },
                "status": "REJECTED_STATIC" if not validation.passed else "NOT_SIMULATED",
                "gates": [],
                "metrics": {},
                "submission_status": "UNSUBMITTED",
                "idea_source": "LOCAL_HEURISTIC" if offline else "MODEL_PROVIDER",
            }
            if offline and validation.passed:
                candidate["status"] = "OFFLINE_DRAFT"
            elif dry_run and validation.passed:
                candidate["status"] = "DRY_RUN_VALIDATED"
            elif validation.passed:
                hypothesis_id = candidate["candidate_id"]
                try:
                    simulation = self.simulator.simulate(
                        idea,
                        hypothesis_id=hypothesis_id,
                        session_id=session_id,
                        session_budget=session_budget,
                        daily_cap=daily_cap,
                        hypothesis_cap=hypothesis_cap,
                    )
                    candidate["simulation_status"] = simulation["status"]
                    candidate["trial_id"] = simulation.get("trial_id")
                    candidate["alpha_id"] = simulation.get("alpha_id")
                    if simulation.get("alpha_id"):
                        metrics, platform, yearly = _evaluation_data(
                            self.brain_client, str(simulation["alpha_id"])
                        )
                        gates = evaluate_gates(
                            metrics, idea.category_target, self.thresholds, platform_checks=platform
                        )
                        candidate["metrics"] = metrics
                        candidate["yearly_pnl"] = yearly
                        candidate["gates"] = [gate.__dict__ for gate in gates]
                        observed_gates_pass = all(
                            gate.passed is True for gate in gates if gate.hard_gate
                        )
                        if observed_gates_pass:
                            candidate["gates"].append(
                                {
                                    "code": "SETTINGS_DISCOVERY",
                                    "passed": False,
                                    "actual": "N/A",
                                    "threshold": (
                                        "Discover accepted test-period and "
                                        "maxTrade/weight-cap settings"
                                    ),
                                    "message": (
                                        "Required simulation settings remain undiscovered; "
                                        "candidate is not fully cleared."
                                    ),
                                    "hard_gate": True,
                                }
                            )
                            candidate["status"] = "NEEDS_SETTINGS_DISCOVERY"
                        else:
                            candidate["status"] = "REJECTED_GATES"
                    else:
                        candidate["status"] = "REJECTED_NO_ALPHA_ID"
                except StopRequested as exc:
                    candidate["status"] = "STOP_REQUESTED"
                    candidate["error"] = str(exc)
                    candidates.append(candidate)
                    break
                except BudgetExceeded as exc:
                    candidate["status"] = "BUDGET_STOP"
                    candidate["error"] = str(exc)
                    candidates.append(candidate)
                    break
                except Exception as exc:
                    candidate["status"] = "SIMULATION_ERROR"
                    candidate["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            candidates.append(candidate)
            if sum(row["status"] == "PASSING_CANDIDATE" for row in candidates) >= maximum_finalists:
                break

        self.report_dir.mkdir(parents=True, exist_ok=True)
        candidates.sort(
            key=lambda row: (
                row["status"] == "PASSING_CANDIDATE",
                row["metrics"].get("sharpe") or float("-inf"),
                row["metrics"].get("fitness") or float("-inf"),
            ),
            reverse=True,
        )
        session_trial_count = (
            self.simulator.ledger.counts(session_id)[0]
            if self.simulator is not None
            else 0
        )
        for row in candidates:
            row["session_trial_count"] = session_trial_count
        report_path = self.report_dir / f"research-{session_id}.json"
        report_path.write_text(json.dumps(candidates, indent=2, default=str), encoding="utf-8")
        for index, row in enumerate(candidates, start=1):
            gate_lines = [
                f"| {gate['code']} | {gate['passed'] if gate['passed'] is not None else 'N/A'} | "
                f"{gate['actual'] if gate['actual'] is not None else 'N/A'} | "
                f"{gate['threshold'] if gate['threshold'] is not None else 'N/A'} |"
                for gate in row["gates"]
            ]
            metric_lines = [
                f"| {key} | {value if value is not None else 'N/A'} |"
                for key, value in row["metrics"].items()
            ]
            card = [
                f"# Candidate {index}: {row['status']}",
                "",
                "**MANUAL REVIEW AND MANUAL SUBMISSION ONLY. This tool never submits.**",
                "",
                f"- Alpha ID: {row.get('alpha_id', 'N/A')}",
                f"- Persistent trial ID: {row.get('trial_id', 'N/A')}",
                f"- Simulations used in this session: {row['session_trial_count']}",
                f"- Submission status: {row['submission_status']}",
                f"- Hypothesis: {row['hypothesis']}",
                f"- Counterparty: {row['counterparty']}",
                f"- Why not a clone: {row['why_not_a_clone']}",
                "",
                "## Expression and settings",
                "",
                f"`{row['expression']}`",
                "",
                "| Setting | Value |",
                "|---|---|",
                *[f"| {key} | {value} |" for key, value in row["settings"].items()],
                *[f"| {key} | {value} |" for key, value in row["undiscovered_settings"].items()],
                "",
                "## Metrics",
                "",
                "| Metric | Value |",
                "|---|---|",
                *(metric_lines or ["| Metrics | N/A |"]),
                "",
                "## Gates",
                "",
                "| Gate | Pass | Actual | Threshold |",
                "|---|---|---|---|",
                *(gate_lines or ["| Static validation | See candidate JSON | N/A | N/A |"]),
                "",
                "## Limits",
                "",
                "Test period and any region-specific maxTrade or weight cap are not guessed. "
                "They must be discovered and verified from this account's live API before a "
                "candidate can be treated as fully evaluated. Robustness checks are also "
                "pending in this build; this card is not a final recommendation.",
            ]
            (self.report_dir / f"candidate-{index}-{session_id}.md").write_text(
                "\n".join(card) + "\n", encoding="utf-8"
            )
        return candidates
