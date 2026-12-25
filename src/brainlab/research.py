"""6-step closed-loop alpha research workflow; all finalists remain unsubmitted."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import requests

from brainlab.audit import _recordset_links, _request_optional, _yearly_records
from brainlab.catalog import CatalogStore
from brainlab.checker import AlphaChecker
from brainlab.config import ThresholdsConfig
from brainlab.decisions import Decision
from brainlab.diagnostics import Diagnosis
from brainlab.evaluator import evaluate_metrics_offline
from brainlab.ledger import TrialLedger
from brainlab.llm import AlphaIdea, SanitizedResearchContext
from brainlab.principles import get_principles_prompt, prioritize_complementary_fields
from brainlab.pyramid import PyramidGap, find_pyramid_gaps
from brainlab.simulator import BudgetExceeded, SimulationTask, StopRequested
from brainlab.validation import auto_repair_idea, load_thresholds, validate_idea

DEFAULT_REPORT_DIR = Path("reports/candidates")
DEFAULT_RUN_LOG_DIR = Path("reports/runs")
DEFAULT_LEDGER_EXPORT_DIR = Path("ledger")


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


_PLATFORM_CHECK_ALIASES: dict[str, set[str]] = {
    "subuniversesharpecheck": {
        "subuniversesharpecheck",
        "lowsubuniversesharpe",
        "subuniversesharpe",
    },
    "isladdercheck": {"isladdercheck", "isladdersharpe", "isladder"},
    "concentratedweightcheck": {"concentratedweightcheck", "concentratedweight"},
    "powerpoolcorrelationcheck": {"powerpoolcorrelationcheck", "powerpoolcorrelation"},
}


def _parse_check_result(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        state = value.lower()
        if state in {"pass", "passed", "true", "ok"}:
            return True
        if state in {"fail", "failed", "false", "error"}:
            return False
    return None


def _platform_check(payload: object, check_name: str) -> bool | None:
    """Read an explicit pass/fail value, never infer a pass from missing details."""
    expected = re.sub(r"[^a-z]", "", check_name.lower())
    aliases = _PLATFORM_CHECK_ALIASES.get(expected, {expected})
    if isinstance(payload, dict):
        item_name = re.sub(r"[^a-z]", "", str(payload.get("name", "")).lower())
        if item_name in aliases:
            for state_key in ("passed", "pass", "isPassed", "result"):
                parsed = _parse_check_result(payload.get(state_key))
                if parsed is not None:
                    return parsed
        for key, value in payload.items():
            normalized = re.sub(r"[^a-z]", "", str(key).lower())
            if normalized in aliases:
                parsed = _parse_check_result(value)
                if parsed is not None:
                    return parsed
                if isinstance(value, dict):
                    for state_key in ("passed", "pass", "isPassed", "result"):
                        parsed = _parse_check_result(value.get(state_key))
                        if parsed is not None:
                            return parsed
            found = _platform_check(value, check_name)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = _platform_check(value, check_name)
            if found is not None:
                return found
    return None


def _self_correlation(payload: object) -> float | None:
    if isinstance(payload, dict) and isinstance(payload.get("schema"), dict):
        properties = payload["schema"].get("properties")
        records = payload.get("records")
        if isinstance(properties, list) and isinstance(records, list):
            if not records:
                return 0.0
            names = [
                re.sub(r"[^a-z]", "", str(prop.get("name", "")).lower())
                if isinstance(prop, dict)
                else ""
                for prop in properties
            ]
            if "correlation" in names:
                idx = names.index("correlation")
                values = []
                for row in records:
                    if isinstance(row, list) and idx < len(row):
                        try:
                            values.append(float(row[idx]))
                        except (TypeError, ValueError):
                            pass
                if values:
                    return max(values)
    return _number(payload, {"correlation", "value"})


def _prod_correlation(payload: object) -> float | None:
    if isinstance(payload, dict) and "max" in payload:
        try:
            return float(payload["max"])
        except (TypeError, ValueError):
            pass
    if isinstance(payload, dict) and isinstance(payload.get("schema"), dict):
        return _self_correlation(payload)
    return _number(payload, {"correlation", "value"})


def _failed_live_checks(check_payload: object, *, category_target: str) -> list[str]:
    """Collect any explicit FAIL results from BRAIN's /alphas/{id}/check endpoint."""
    if not isinstance(check_payload, dict):
        return []
    is_block = check_payload.get("is")
    checks = is_block.get("checks") if isinstance(is_block, dict) else check_payload.get("checks")
    if not isinstance(checks, list):
        return []
    exempt = {"IS_LADDER_SHARPE"} if category_target.lower() in {"atom", "powerpool"} else set()
    if category_target.lower() == "powerpool":
        exempt.add("PROD_CORRELATION")
    failed: list[str] = []
    for entry in checks:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).strip()
        if name.upper() in exempt:
            continue
        state = _parse_check_result(entry.get("result", entry.get("passed", entry.get("status"))))
        if state is False and name:
            failed.append(name)
    return failed


def _sub_universe_sharpe(check_payload: object) -> float | None:
    if isinstance(check_payload, dict):
        is_block = check_payload.get("is")
        checks = is_block.get("checks") if isinstance(is_block, dict) else None
        if isinstance(checks, list):
            for entry in checks:
                if not isinstance(entry, dict):
                    continue
                name = re.sub(r"[^a-z]", "", str(entry.get("name", "")).lower())
                if name in {"lowsubuniversesharpe", "subuniversesharpe"} and "value" in entry:
                    try:
                        return float(entry["value"])
                    except (TypeError, ValueError):
                        pass
    return _number(check_payload, {"subuniversesharpe", "subuniversesharperatio"})


def _check_metric_value(check_payload: object, normalized_names: set[str]) -> float | None:
    """Extract numeric check value (e.g. PROD_CORRELATION / SELF_CORRELATION) from /check."""
    if not isinstance(check_payload, dict):
        return None
    is_block = check_payload.get("is")
    checks = is_block.get("checks") if isinstance(is_block, dict) else check_payload.get("checks")
    if not isinstance(checks, list):
        return None
    for entry in checks:
        if not isinstance(entry, dict):
            continue
        name = re.sub(r"[^a-z]", "", str(entry.get("name", "")).lower())
        if name in normalized_names and entry.get("value") is not None:
            try:
                return float(entry["value"])
            except (TypeError, ValueError):
                pass
    return None


def _response_json(client: Any, path: str) -> dict[str, Any]:
    try:
        payload = _request_optional(client, path)
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status == 429:
            time.sleep(20.0)
            try:
                payload = _request_optional(client, path)
            except requests.HTTPError as retry_exc:
                retry_status = (
                    retry_exc.response.status_code if retry_exc.response is not None else None
                )
                if retry_status in (403, 404, 422, 429):
                    return {}
                raise
        elif status in (403, 404, 422):
            return {}
        else:
            raise
    return payload or {}


def _evaluation_data(
    client: Any,
    alpha_id: str,
    *,
    category_target: str = "Regular",
) -> tuple[dict[str, float | None], dict[str, bool | None], list[dict[str, Any]], dict[str, Any]]:
    detail = _response_json(client, f"/alphas/{alpha_id}")
    quick_sharpe = _number(detail, {"sharpe", "sharperatio"})
    quick_fitness = _number(detail, {"fitness"})
    is_powerpool = category_target.strip().lower() == "powerpool"
    need_expensive_checks = quick_sharpe is None or (
        quick_sharpe >= 1.0
        if is_powerpool
        else (quick_fitness is None or (quick_sharpe >= 1.58 and quick_fitness >= 1.0))
    )
    non_corr_failures: list[str] = []
    if need_expensive_checks:
        check = _response_json(client, f"/alphas/{alpha_id}/check")
        non_corr_failures = [
            name
            for name in _failed_live_checks(check, category_target=category_target)
            if name.upper()
            not in {"SELF_CORRELATION", "PROD_CORRELATION", "POWER_POOL_CORRELATION"}
        ]
        if non_corr_failures:
            self_corr, prod_corr = {}, {}
        elif is_powerpool:
            self_corr = _response_json(client, f"/alphas/{alpha_id}/correlations/power-pool")
            if not self_corr:
                self_corr = _response_json(client, f"/alphas/{alpha_id}/correlations/self")
            prod_corr = {}
        else:
            self_corr = _response_json(client, f"/alphas/{alpha_id}/correlations/self")
            prod_corr = _response_json(client, f"/alphas/{alpha_id}/correlations/prod")
    else:
        check, self_corr, prod_corr = {}, {}, {}
    combined = {"detail": detail, "check": check}
    yearly: list[dict[str, Any]] = []
    if need_expensive_checks and not non_corr_failures:
        links = _recordset_links(detail)
        if not links:
            links = [f"/alphas/{alpha_id}/recordsets/yearly-stats"]
        for link in links:
            recordset = _response_json(client, link)
            if recordset:
                yearly.extend(_yearly_records(recordset))
    yearly_pnl = [row["pnl"] for row in yearly]
    yearly_share = None
    total_yearly_pnl = sum(yearly_pnl)
    if yearly_pnl and total_yearly_pnl > 0:
        yearly_share = max(yearly_pnl) / total_yearly_pnl
    raw_margin = _number(combined, {"margin"})
    margin_bps = (
        round(raw_margin * 10000.0, 4)
        if raw_margin is not None and abs(raw_margin) < 0.5
        else raw_margin
    )
    effective_check = (
        check
        if isinstance(check, dict) and (check.get("is") or check.get("checks"))
        else detail
    )
    self_corr_val = _self_correlation(self_corr)
    if self_corr_val is None and is_powerpool:
        self_corr_val = _prod_correlation(self_corr)
    if self_corr_val is None:
        self_corr_val = _check_metric_value(
            effective_check, {"powerpoolcorrelation", "selfcorrelation"}
        )
    prod_corr_val = _prod_correlation(prod_corr)
    if prod_corr_val is None:
        prod_corr_val = _check_metric_value(effective_check, {"prodcorrelation"})
    metrics: dict[str, float | None] = {
        "sharpe": _number(combined, {"sharpe", "sharperatio"}),
        "fitness": _number(combined, {"fitness"}),
        "turnover": _number(combined, {"turnover"}),
        "returns": _number(combined, {"returns", "annualizedreturns"}),
        "margin": margin_bps,
        "drawdown": _number(combined, {"drawdown", "maxdrawdown"}),
        "long_count": _number(combined, {"longcount", "longpositioncount"}),
        "short_count": _number(combined, {"shortcount", "shortpositioncount"}),
        "self_correlation": self_corr_val,
        "production_correlation": prod_corr_val,
        "max_single_year_pnl_share": yearly_share,
        "sub_universe_sharpe": _sub_universe_sharpe(effective_check),
        "recent_sharpe": _number(combined, {"recentsharpe", "isladdersharpe"}),
    }
    platform_checks = {
        name: _platform_check(effective_check, name)
        for name in (
            "sub_universe_sharpe_check",
            "is_ladder_check",
            "concentrated_weight_check",
            "power_pool_correlation_check",
        )
    }
    return metrics, platform_checks, yearly, effective_check


def build_context(
    catalog: CatalogStore,
    theme: str,
    *,
    used_field_ids: list[str],
    used_dataset_ids: list[str] | None = None,
    dataset_category: str = "",
    min_coverage: float = 0.70,
    journal_summaries: list[str] | None = None,
) -> SanitizedResearchContext:
    """Select field metadata locally; no raw values or credentials enter the LLM context."""
    theme_terms = list(dict.fromkeys(re.findall(r"[a-z0-9]+", theme.casefold())))
    search_terms = [theme, *theme_terms]
    fields_by_id: dict[str, dict[str, Any]] = {}

    if dataset_category and hasattr(catalog, "search_fields_by_category"):
        for row in catalog.search_fields_by_category(
            dataset_category, min_coverage=min_coverage, limit=150
        ):
            fields_by_id.setdefault(row["id"], row)

    for term in search_terms:
        if len(term.strip()) < 3:
            continue
        for row in catalog.search_fields(term, limit=300):
            fields_by_id.setdefault(row["id"], row)
    fields = list(fields_by_id.values())
    if not fields:
        fields = catalog.search_fields("", limit=300)
    used_field_set = set(used_field_ids)
    unused_fields = [row for row in fields if row["id"] not in used_field_set]
    if unused_fields:
        fields = unused_fields
    term_set = set(theme_terms)
    cat_fold = dataset_category.casefold()

    def relevance(row: dict[str, Any]) -> tuple[int, int, int, float, str]:
        text = (
            " ".join(
                str(row.get(key, ""))
                for key in ("id", "dataset_id", "category", "subcategory", "description")
            )
            .casefold()
            .replace("_", " ")
        )
        matched = sum(term in set(re.findall(r"[a-z0-9]+", text)) for term in term_set)
        cat_match = int(bool(cat_fold) and str(row.get("category", "")).casefold() == cat_fold)
        usable_type = int(str(row.get("data_type", "")).upper() in {"MATRIX", "VECTOR", ""})
        coverage = float(row["coverage"]) if row.get("coverage") is not None else -1.0
        return usable_type, cat_match, matched, coverage, str(row["id"])

    used_families = set(used_dataset_ids or [])
    if used_families:
        diverse = [row for row in fields if row["dataset_id"] not in used_families]
        if len(diverse) >= 3:
            fields = diverse
    fields.sort(key=relevance, reverse=True)
    fields = prioritize_complementary_fields(fields, dataset_category=dataset_category)
    fields = fields[:100]
    if not fields:
        raise ValueError("The local catalog has no fields. Run 'brainlab catalog sync' first.")
    operators = catalog.search_operators(limit=300)
    if not operators:
        raise ValueError("The local catalog has no operators. Run 'brainlab catalog sync' first.")
    inferred_cat = dataset_category or str(fields[0].get("category", "") or "")
    principle_note = get_principles_prompt(inferred_cat, theme)
    combined_notes = [principle_note, *(journal_summaries or [])]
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
        "journal_summaries": combined_notes[:100],
    }
    return SanitizedResearchContext.model_validate(payload)


def _infer_dataset_category(idea: AlphaIdea, context: SanitizedResearchContext) -> str:
    if idea.dataset_category.strip():
        return idea.dataset_category.strip()
    by_id = {f.field_id: f.category for f in context.catalog_fields if f.category}
    for fid in idea.fields:
        if by_id.get(fid):
            return by_id[fid]
    return ""


def _build_candidate_dict(
    *,
    idea: AlphaIdea,
    theme: str,
    candidate_id: str,
    hypothesis_id: str,
    dataset_category: str,
    validation_passed: bool,
    validation_issues: list[dict[str, Any]],
    offline: bool,
    dry_run: bool,
    iteration: int = 1,
    parent_trial_id: int | None = None,
) -> dict[str, Any]:
    effective_settings = idea.settings.model_dump(by_alias=True)
    effective_settings.setdefault("visualization", False)
    effective_settings.setdefault("testPeriod", "P0Y0M0D")
    effective_settings.setdefault("maxTrade", "OFF")
    status = "REJECTED_STATIC" if not validation_passed else "NOT_SIMULATED"
    if offline and validation_passed:
        status = "OFFLINE_DRAFT"
    elif dry_run and validation_passed:
        status = "DRY_RUN_VALIDATED"
    return {
        "candidate_id": candidate_id,
        "hypothesis_id": hypothesis_id,
        "parent_trial_id": parent_trial_id,
        "iteration": iteration,
        "created_at": datetime.now(UTC).isoformat(),
        "theme": theme,
        "dataset_category": dataset_category,
        "hypothesis": idea.hypothesis,
        "inefficiency": idea.inefficiency,
        "counterparty": idea.counterparty,
        "horizon": idea.horizon,
        "expected_sign": idea.expected_sign,
        "failure_conditions": idea.failure_conditions,
        "falsification_test": idea.falsification_test,
        "why_not_a_clone": idea.why_not_a_clone,
        "expression": idea.expression,
        "fields": idea.fields,
        "category": idea.category_target,
        "settings": effective_settings,
        "validation": {"passed": validation_passed, "issues": validation_issues},
        "status": status,
        "gates": [],
        "metrics": {},
        "diagnosis": {},
        "pyramid_tier": "draft",
        "submission_status": "UNSUBMITTED",
        "idea_source": "LOCAL_HEURISTIC" if offline else "MODEL_PROVIDER",
    }


class ResearchRunner:
    def __init__(
        self,
        *,
        catalog: CatalogStore,
        generator: Callable[[SanitizedResearchContext], AlphaIdea],
        simulator: Any,
        brain_client: Any,
        report_dir: Path = DEFAULT_REPORT_DIR,
        run_log_dir: Path | None = None,
        ledger_export_dir: Path | None = None,
        thresholds: dict[str, Any] | None = None,
        batch_generator: Callable[[SanitizedResearchContext, int], list[AlphaIdea]] | None = None,
        refiner: Callable[[SanitizedResearchContext, AlphaIdea, str], AlphaIdea] | None = None,
        checker: AlphaChecker | None = None,
    ) -> None:
        self.catalog = catalog
        self.generator = generator
        self.simulator = simulator
        self.brain_client = brain_client
        self.report_dir = report_dir
        self.run_log_dir = (
            run_log_dir
            if run_log_dir is not None
            else (
                DEFAULT_RUN_LOG_DIR
                if report_dir == DEFAULT_REPORT_DIR
                else report_dir.parent / "runs"
            )
        )
        self.ledger_export_dir = (
            ledger_export_dir
            if ledger_export_dir is not None
            else (
                DEFAULT_LEDGER_EXPORT_DIR
                if report_dir == DEFAULT_REPORT_DIR
                else report_dir.parent / "ledger"
            )
        )
        self.thresholds = thresholds or load_thresholds()
        self.batch_generator = batch_generator
        self.refiner = refiner
        self.checker = checker or AlphaChecker(checker_refiner=refiner, thresholds=self.thresholds)

    def _ledger(self) -> TrialLedger | None:
        return getattr(self.simulator, "ledger", None) if self.simulator is not None else None

    def _select_gaps(
        self, *, region: str, delay: int, preferred_category: str = ""
    ) -> list[PyramidGap]:
        ledger = self._ledger()
        if ledger is None or not hasattr(self.catalog, "dataset_categories"):
            return []
        min_cov = float(self.thresholds["catalog"]["min_field_coverage"])
        preferred = [preferred_category] if preferred_category else None
        return find_pyramid_gaps(
            self.catalog,
            ledger,
            region=region,
            delay=delay,
            min_coverage=min_cov,
            preferred_categories=preferred,
        )

    def _generate_wave(
        self,
        context: SanitizedResearchContext,
        *,
        count: int,
    ) -> list[AlphaIdea]:
        if self.batch_generator is not None and count > 1:
            return self.batch_generator(context, count)
        return [self.generator(context)]

    def _evaluate_simulation_outcome(
        self,
        *,
        idea: AlphaIdea,
        context: SanitizedResearchContext,
        candidate: dict[str, Any],
        sim_result: dict[str, Any],
        dataset_category: str,
        iteration: int,
        max_iterations: int,
    ) -> tuple[Diagnosis, AlphaIdea | None]:
        ledger = self._ledger()
        candidate["simulation_status"] = sim_result.get("status")
        candidate["trial_id"] = sim_result.get("trial_id")
        candidate["simulation_id"] = sim_result.get("simulation_id")
        candidate["alpha_id"] = sim_result.get("alpha_id")

        if sim_result.get("fatal_stop") == "StopRequested":
            candidate["status"] = "STOP_REQUESTED"
            candidate["error"] = sim_result.get("error", "")
            return Diagnosis("STOP_BUDGET", candidate["error"]), None
        if sim_result.get("fatal_stop") == "BudgetExceeded":
            candidate["status"] = "BUDGET_STOP"
            candidate["error"] = sim_result.get("error", "")
            return Diagnosis("STOP_BUDGET", candidate["error"]), None

        alpha_id = sim_result.get("alpha_id")
        if not alpha_id:
            err_detail = str(sim_result.get("error_detail") or sim_result.get("error") or "")
            candidate["status"] = "SIMULATION_ERROR" if err_detail else "REJECTED_NO_ALPHA_ID"
            if err_detail:
                candidate["error"] = err_detail
            decision = self.checker.evaluate_and_decide(
                idea=idea,
                context=context,
                metrics={},
                gates=[],
                error_detail=err_detail or "No alpha ID returned",
                iteration=iteration,
                max_iterations=max_iterations,
            )
            diag = decision.diagnosis or Diagnosis("STOP_ERROR", decision.reason)
            candidate["diagnosis"] = diag.__dict__
            candidate["checker_verdict"] = decision.verdict
            if ledger is not None and sim_result.get("trial_id"):
                ledger.record_evaluation(
                    int(sim_result["trial_id"]),
                    metrics={},
                    is_eligible=False,
                    pyramid_tier="draft",
                    decision=diag.action,
                    diagnosis=diag.reason,
                    region=idea.settings.region,
                    delay=idea.settings.delay,
                    dataset_category=dataset_category,
                )
            return diag, decision.refined_idea

        metrics, platform, yearly, raw_check = _evaluation_data(
            self.brain_client, str(alpha_id), category_target=idea.category_target
        )
        failed_live = _failed_live_checks(raw_check, category_target=idea.category_target)
        thresholds_cfg = ThresholdsConfig.model_validate(self.thresholds)
        outcome = evaluate_metrics_offline(
            metrics=metrics,
            category_target=idea.category_target,
            thresholds_cfg=thresholds_cfg,
            platform_checks=platform,
            failed_live_checks=failed_live,
            ledger=ledger,
            family_id=candidate.get("family_id", ""),
            dataset_category=dataset_category,
            region=idea.settings.region,
            hypothesis_id=candidate.get("hypothesis_id", ""),
            parent_trial_id=candidate.get("parent_trial_id"),
            iteration=iteration,
            idea=idea,
            yearly_records=yearly,
        )
        gates = outcome.gates
        candidate["metrics"] = outcome.metrics
        candidate["yearly_pnl"] = yearly
        candidate["failed_live_checks"] = outcome.failed_live_checks
        candidate["gates"] = [gate.__dict__ for gate in gates]
        candidate["completeness"] = outcome.completeness.value
        candidate["config_hash"] = outcome.config_hash
        candidate["eligibility_status"] = outcome.manual_submission_status.value
        candidate["submission_status"] = "UNSUBMITTED"
        observed_gates_pass = outcome.is_eligible

        decision = self.checker.evaluate_and_decide(
            idea=idea,
            context=context,
            metrics=outcome.metrics,
            gates=gates,
            failed_live_checks=outcome.failed_live_checks,
            iteration=iteration,
            max_iterations=max_iterations,
        )
        diag = decision.diagnosis or Diagnosis(
            outcome.decision.value, outcome.diagnostics.summary_text
        )
        if not observed_gates_pass and decision.verdict == "SUBMITTABLE_EXCELLENT":
            diag = Diagnosis(
                outcome.decision.value,
                outcome.diagnostics.summary_text,
            )
        candidate["diagnosis"] = outcome.diagnostics.to_dict()
        candidate["checker_verdict"] = (
            "SUBMITTABLE_EXCELLENT"
            if observed_gates_pass
            else (
                "INCOMPLETE_DATA"
                if outcome.decision == Decision.INCOMPLETE_DATA
                else decision.verdict
            )
        )
        candidate["status"] = (
            "PASSING_CANDIDATE"
            if observed_gates_pass
            else (
                "INCOMPLETE_EVALUATION"
                if outcome.decision == Decision.INCOMPLETE_DATA
                else "REJECTED_GATES"
            )
        )
        candidate["pyramid_tier"] = "confirmed" if observed_gates_pass else "draft"

        if ledger is not None and sim_result.get("trial_id"):
            ledger.record_evaluation(
                int(sim_result["trial_id"]),
                metrics=outcome.metrics,
                is_eligible=observed_gates_pass,
                pyramid_tier="confirmed" if observed_gates_pass else "draft",
                decision=outcome.decision.value,
                diagnosis=outcome.diagnostics.summary_text,
                completeness=outcome.completeness.value,
                diagnostics_json=outcome.diagnostics.to_json(),
                manual_submission_status=outcome.manual_submission_status.value,
                config_hash=outcome.config_hash,
                region=idea.settings.region,
                delay=idea.settings.delay,
                dataset_category=dataset_category,
            )
            ledger.update_hypothesis_status(
                candidate["hypothesis_id"],
                "VALIDATED" if observed_gates_pass else outcome.decision.value,
            )
        return diag, (None if observed_gates_pass else decision.refined_idea)

    def run(
        self,
        theme: str = "",
        *,
        session_id: str,
        session_budget: int,
        daily_cap: int,
        dry_run: bool = False,
        offline: bool = False,
        stop_on_first_pass: bool = False,
        target_finalists: int | None = None,
        batch_size: int = 1,
        concurrency: int = 1,
        use_multi_sim: bool = True,
        multi_region_check: bool = False,
        region: str = "USA",
        auto_gap: bool = False,
        auto_rotate: bool = True,
        dataset_category: str = "",
        progress_fn: Callable[[str], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute the 6-step closed-loop alpha research workflow."""
        config = self.thresholds["search"]
        max_ideas = int(config["max_ideas_per_theme"])
        hypothesis_cap = int(config["max_simulations_per_hypothesis"])
        maximum_finalists = (
            1 if stop_on_first_pass else max(1, int(target_finalists or config["max_finalists"]))
        )
        min_cov = float(self.thresholds["catalog"]["min_field_coverage"])

        # Step 1: FIND A PYRAMID GAP
        gaps = self._select_gaps(region=region, delay=1, preferred_category=dataset_category)
        active_gap: PyramidGap | None = gaps[0] if gaps else None
        effective_category = dataset_category or (
            active_gap.dataset_category if (auto_gap and active_gap is not None) else ""
        )
        effective_theme = theme.strip()
        if not effective_theme:
            if active_gap is not None:
                effective_theme = active_gap.suggested_theme
            else:
                raise ValueError("Theme must contain 1 to 200 characters (or use --auto-gap).")
        if len(effective_theme) > 200:
            raise ValueError("Theme must contain 1 to 200 characters.")

        if progress_fn and active_gap is not None:
            progress_fn(
                f"[Step 1: Pyramid Gap] Top gap={active_gap.region} D{active_gap.delay} "
                f"{active_gap.dataset_category} (confirmed={active_gap.confirmed_count}, "
                f"usable_fields={active_gap.usable_fields}) -> theme='{effective_theme}'"
            )

        ledger = self._ledger()
        used_ids: set[str] = set()
        used_families: set[str] = set()
        journal_notes: list[str] = []
        candidates: list[dict[str, Any]] = []
        simulations_attempted = 0
        consecutive_kills = 0
        kill_limit = int(config.get("consecutive_kills_before_theme_switch", 4))
        gap_cursor = 0

        if dry_run or offline:
            max_waves = max_ideas
        else:
            max_waves = max(max_ideas, session_budget * 4)

        use_batch_mode = (
            not (dry_run or offline)
            and self.simulator is not None
            and hasattr(self.simulator, "simulate_batch")
            and (batch_size > 1 or concurrency > 1 or self.batch_generator is not None)
            and not (
                stop_on_first_pass
                and batch_size <= 1
                and concurrency <= 1
                and self.batch_generator is None
            )
        )

        wave = 0
        while wave < max_waves:
            wave += 1
            if not (dry_run or offline) and simulations_attempted >= session_budget:
                break
            if sum(row["status"] == "PASSING_CANDIDATE" for row in candidates) >= maximum_finalists:
                break
            if dry_run or offline:
                if len(candidates) >= max_ideas:
                    break

            # Auto-rotate pyramid gap after consecutive kills to pursue 2-3 passing alphas.
            if (auto_gap or auto_rotate) and gaps and consecutive_kills >= kill_limit:
                gap_cursor = (gap_cursor + 1) % len(gaps)
                active_gap = gaps[gap_cursor]
                effective_category = active_gap.dataset_category
                effective_theme = active_gap.suggested_theme
                consecutive_kills = 0
                used_families.clear()
                if progress_fn:
                    progress_fn(
                        f"[Step 1: Gap Rotate] Switching to {effective_category} "
                        f"-> '{effective_theme}'"
                    )

            context = build_context(
                self.catalog,
                effective_theme,
                used_field_ids=sorted(used_ids),
                used_dataset_ids=sorted(used_families),
                dataset_category=effective_category,
                min_coverage=min_cov,
                journal_summaries=journal_notes[-20:],
            )

            # Step 2: FORM DISTINCT HYPOTHESES
            remaining_budget = (
                max_ideas - len(candidates)
                if (dry_run or offline)
                else max(1, session_budget - simulations_attempted)
            )
            wave_target = (
                min(max(1, batch_size), remaining_budget, 10)
                if (self.batch_generator is not None and not stop_on_first_pass)
                else (
                    min(max_ideas, remaining_budget)
                    if self.batch_generator is not None and (dry_run or offline)
                    else 1
                )
            )
            ideas = self._generate_wave(context, count=wave_target)
            catalog_families = {row.field_id: row.dataset for row in context.catalog_fields}

            screened_tasks: list[tuple[AlphaIdea, dict[str, Any], SanitizedResearchContext]] = []
            for idea in ideas:
                if (
                    not (dry_run or offline)
                    and simulations_attempted + len(screened_tasks) >= session_budget
                ):
                    break
                if (dry_run or offline) and len(candidates) + len(screened_tasks) >= max_ideas:
                    break

                # Step 3: VALIDATE AND SCREEN (with deterministic auto-repair)
                validation = validate_idea(idea, context, self.thresholds)
                if not validation.passed:
                    repaired = auto_repair_idea(idea, context, self.thresholds)
                    if repaired is not None:
                        idea = repaired
                        validation = validate_idea(idea, context, self.thresholds)
                    elif self.refiner is not None and not (dry_run or offline):
                        issue_msg = "; ".join(
                            f"{iss.code}: {iss.message}" for iss in validation.issues
                        )
                        try:
                            llm_fixed = self.refiner(
                                context, idea, f"Fix static validation failure(s): {issue_msg}"
                            )
                            if validate_idea(llm_fixed, context, self.thresholds).passed:
                                idea = llm_fixed
                                validation = validate_idea(idea, context, self.thresholds)
                        except Exception:
                            pass

                used_ids.update(idea.fields)
                used_families.update(
                    catalog_families[fid] for fid in idea.fields if catalog_families.get(fid)
                )
                cat_name = _infer_dataset_category(idea, context) or effective_category
                hyp_id = str(uuid4())
                if ledger is not None:
                    ledger.upsert_hypothesis(
                        hypothesis_id=hyp_id,
                        theme=effective_theme,
                        region=idea.settings.region,
                        delay=idea.settings.delay,
                        category_target=idea.category_target,
                        dataset_category=cat_name,
                        hypothesis=idea.hypothesis,
                        inefficiency=idea.inefficiency,
                        counterparty=idea.counterparty,
                        horizon=idea.horizon,
                        expected_sign=idea.expected_sign,
                        failure_conditions=idea.failure_conditions,
                        falsification_test=idea.falsification_test,
                        fields=idea.fields,
                        status="SCREENING" if validation.passed else "REJECTED_STATIC",
                    )

                cand = _build_candidate_dict(
                    idea=idea,
                    theme=effective_theme,
                    candidate_id=hyp_id,
                    hypothesis_id=hyp_id,
                    dataset_category=cat_name,
                    validation_passed=validation.passed,
                    validation_issues=[issue.__dict__ for issue in validation.issues],
                    offline=offline,
                    dry_run=dry_run,
                )
                if offline or dry_run or not validation.passed:
                    candidates.append(cand)
                    if not validation.passed and progress_fn:
                        codes = ", ".join(issue.code for issue in validation.issues)
                        progress_fn(f"[Step 3: Static Reject] ({codes}) {idea.expression}")
                else:
                    screened_tasks.append((idea, cand, context))

            if not screened_tasks:
                continue

            # Simulate screened candidates (single or multi-sim batch)
            sim_outcomes: list[
                tuple[AlphaIdea, dict[str, Any], dict[str, Any], SanitizedResearchContext]
            ] = []
            fatal_stop_hit = False

            if use_batch_mode and len(screened_tasks) >= 1:
                tasks = [
                    SimulationTask(
                        idea=idea,
                        hypothesis_id=cand["hypothesis_id"],
                        iteration=1,
                        dataset_category=cand["dataset_category"],
                        family_id=cand.get("family_id", ""),
                        candidate_index=idx,
                    )
                    for idx, (idea, cand, _) in enumerate(screened_tasks)
                ]
                simulations_attempted += len(tasks)
                if progress_fn:
                    progress_fn(
                        f"[Step 3: Batch Sim] Submitting {len(tasks)} alpha(s) "
                        f"({simulations_attempted}/{session_budget} used)..."
                    )
                batch_results = self.simulator.simulate_batch(
                    tasks,
                    session_id=session_id,
                    session_budget=session_budget,
                    daily_cap=daily_cap,
                    hypothesis_cap=hypothesis_cap,
                    batch_size=max(1, batch_size),
                    concurrency=max(1, concurrency),
                    use_multi_sim=use_multi_sim,
                )
                by_idx = {res["candidate_index"]: res for res in batch_results}
                for idx, (idea, cand, ctx) in enumerate(screened_tasks):
                    res = by_idx.get(
                        idx, {"status": "SIMULATION_ERROR", "error": "Missing batch result"}
                    )
                    sim_outcomes.append((idea, cand, res, ctx))
                    if res.get("fatal_stop"):
                        fatal_stop_hit = True
            else:
                for idea, cand, ctx in screened_tasks:
                    simulations_attempted += 1
                    if progress_fn:
                        progress_fn(
                            f"[Sim {simulations_attempted}/{session_budget}] "
                            f"Running: {idea.expression}"
                        )
                    try:
                        sim_res = self.simulator.simulate(
                            idea,
                            hypothesis_id=cand["hypothesis_id"],
                            session_id=session_id,
                            session_budget=session_budget,
                            daily_cap=daily_cap,
                            hypothesis_cap=hypothesis_cap,
                            dataset_category=cand["dataset_category"],
                            family_id=cand.get("family_id", ""),
                        )
                        sim_outcomes.append((idea, cand, sim_res, ctx))
                    except StopRequested as exc:
                        cand["status"] = "STOP_REQUESTED"
                        cand["error"] = str(exc)
                        candidates.append(cand)
                        fatal_stop_hit = True
                        break
                    except BudgetExceeded as exc:
                        cand["status"] = "BUDGET_STOP"
                        cand["error"] = str(exc)
                        candidates.append(cand)
                        fatal_stop_hit = True
                        break
                    except Exception as exc:
                        err_msg = f"{type(exc).__name__}: {str(exc)[:300]}"
                        cand["status"] = "SIMULATION_ERROR"
                        cand["error"] = err_msg
                        sim_outcomes.append(
                            (
                                idea,
                                cand,
                                {"status": "SIMULATION_ERROR", "error_detail": str(exc)[:300]},
                                ctx,
                            )
                        )
                        if progress_fn:
                            progress_fn(f"  -> Simulation error: {err_msg}")

            # Step 4 & Step 5: Concurrent Evaluation + Multi-Round Checker AI Refinement
            pending_evals = sim_outcomes
            while pending_evals:
                refinement_tasks: list[
                    tuple[AlphaIdea, dict[str, Any], Diagnosis, SanitizedResearchContext]
                ] = []

                def _eval_one(
                    item: tuple[
                        AlphaIdea, dict[str, Any], dict[str, Any], SanitizedResearchContext
                    ],
                ) -> tuple[
                    AlphaIdea,
                    dict[str, Any],
                    Diagnosis,
                    AlphaIdea | None,
                    SanitizedResearchContext,
                ]:
                    idea_obj, cand_obj, sim_res_obj, ctx_obj = item
                    if cand_obj["status"] in {"STOP_REQUESTED", "BUDGET_STOP"}:
                        return (
                            idea_obj,
                            cand_obj,
                            Diagnosis("STOP_BUDGET", cand_obj.get("error", "")),
                            None,
                            ctx_obj,
                        )
                    diag_obj, next_idea = self._evaluate_simulation_outcome(
                        idea=idea_obj,
                        context=ctx_obj,
                        candidate=cand_obj,
                        sim_result=sim_res_obj,
                        dataset_category=cand_obj["dataset_category"],
                        iteration=int(cand_obj.get("iteration", 1)),
                        max_iterations=hypothesis_cap,
                    )
                    return idea_obj, cand_obj, diag_obj, next_idea, ctx_obj

                eval_workers = min(max(1, concurrency), max(1, len(pending_evals)))
                if eval_workers > 1 and len(pending_evals) > 1:
                    with ThreadPoolExecutor(max_workers=eval_workers) as pool:
                        futs = [pool.submit(_eval_one, item) for item in pending_evals]
                        evaluated = [fut.result() for fut in as_completed(futs)]
                else:
                    evaluated = [_eval_one(item) for item in pending_evals]

                for _idea_obj, cand_obj, diag_obj, next_idea, ctx_obj in evaluated:
                    candidates.append(cand_obj)
                    if cand_obj["status"] == "PASSING_CANDIDATE":
                        consecutive_kills = 0
                        if multi_region_check and hasattr(
                            self.simulator, "simulate_region_agnostic"
                        ):
                            try:
                                ra_res = self.simulator.simulate_region_agnostic(_idea_obj)
                                cand_obj["multi_region"] = ra_res.get("children", [])
                            except Exception as exc:
                                cand_obj["multi_region_error"] = str(exc)[:200]
                        if progress_fn:
                            m = cand_obj["metrics"]
                            progress_fn(
                                f"  -> Alpha {cand_obj.get('alpha_id')} | "
                                f"Sharpe={m.get('sharpe')} Fitness={m.get('fitness')} "
                                f"Turnover={m.get('turnover')} "
                                f"ProdCorr={m.get('production_correlation')} | "
                                "SUBMITTABLE_EXCELLENT (ALL GATES PASSED)"
                            )
                    elif cand_obj["status"] in {"REJECTED_GATES", "SIMULATION_ERROR"}:
                        journal_notes.append(
                            f"{cand_obj['expression']} -> {diag_obj.action}: {diag_obj.reason}"
                        )
                        if progress_fn and cand_obj.get("alpha_id"):
                            m = cand_obj["metrics"]
                            failed = [
                                g["code"]
                                for g in cand_obj["gates"]
                                if g["hard_gate"] and g["passed"] is not True
                            ]
                            progress_fn(
                                f"  -> Alpha {cand_obj['alpha_id']} "
                                f"(iter {cand_obj.get('iteration', 1)}) | "
                                f"Sharpe={m.get('sharpe')} Fitness={m.get('fitness')} "
                                f"Turnover={m.get('turnover')} "
                                f"ProdCorr={m.get('production_correlation')} | "
                                f"Failed: {', '.join(failed)} | "
                                f"Checker: {cand_obj.get('checker_verdict')}"
                            )
                        if (
                            next_idea is not None
                            and not fatal_stop_hit
                            and simulations_attempted < session_budget
                            and int(cand_obj.get("iteration", 1)) < hypothesis_cap
                        ):
                            refinement_tasks.append((next_idea, cand_obj, diag_obj, ctx_obj))
                        else:
                            consecutive_kills += 1

                    if (
                        sum(row["status"] == "PASSING_CANDIDATE" for row in candidates)
                        >= maximum_finalists
                    ):
                        break

                if (
                    not refinement_tasks
                    or fatal_stop_hit
                    or simulations_attempted >= session_budget
                    or sum(row["status"] == "PASSING_CANDIDATE" for row in candidates)
                    >= maximum_finalists
                ):
                    break

                # Simulate next round of Checker-refined alphas (concurrently when > 1)
                next_round: list[
                    tuple[AlphaIdea, dict[str, Any], dict[str, Any], SanitizedResearchContext]
                ] = []
                round_tasks: list[tuple[AlphaIdea, dict[str, Any], SanitizedResearchContext]] = []
                for refined_idea, orig_cand, diag_obj, ctx_obj in refinement_tasks:
                    if simulations_attempted + len(round_tasks) >= session_budget:
                        break
                    next_iter = int(orig_cand.get("iteration", 1)) + 1
                    ref_cand = _build_candidate_dict(
                        idea=refined_idea,
                        theme=effective_theme,
                        candidate_id=str(uuid4()),
                        hypothesis_id=orig_cand["hypothesis_id"],
                        dataset_category=orig_cand["dataset_category"],
                        validation_passed=True,
                        validation_issues=[],
                        offline=False,
                        dry_run=False,
                        iteration=next_iter,
                        parent_trial_id=orig_cand.get("trial_id"),
                    )
                    round_tasks.append((refined_idea, ref_cand, ctx_obj))
                    if progress_fn:
                        progress_fn(f"[Step 4: Checker Refine iter={next_iter}] {diag_obj.reason}")

                if not round_tasks:
                    break

                if use_batch_mode and len(round_tasks) > 1:
                    sim_batch_tasks = [
                        SimulationTask(
                            idea=r_idea,
                            hypothesis_id=r_cand["hypothesis_id"],
                            parent_trial_id=r_cand.get("parent_trial_id"),
                            iteration=int(r_cand["iteration"]),
                            dataset_category=r_cand["dataset_category"],
                            family_id=r_cand.get("family_id", ""),
                            candidate_index=idx,
                        )
                        for idx, (r_idea, r_cand, _) in enumerate(round_tasks)
                    ]
                    simulations_attempted += len(sim_batch_tasks)
                    batch_res = self.simulator.simulate_batch(
                        sim_batch_tasks,
                        session_id=session_id,
                        session_budget=session_budget,
                        daily_cap=daily_cap,
                        hypothesis_cap=hypothesis_cap,
                        batch_size=max(1, batch_size),
                        concurrency=max(1, concurrency),
                        use_multi_sim=use_multi_sim,
                    )
                    by_idx = {res["candidate_index"]: res for res in batch_res}
                    for idx, (r_idea, r_cand, ctx_obj) in enumerate(round_tasks):
                        res = by_idx.get(
                            idx, {"status": "SIMULATION_ERROR", "error": "Missing batch result"}
                        )
                        next_round.append((r_idea, r_cand, res, ctx_obj))
                        if res.get("fatal_stop"):
                            fatal_stop_hit = True
                else:
                    for r_idea, r_cand, ctx_obj in round_tasks:
                        simulations_attempted += 1
                        try:
                            sim_res = self.simulator.simulate(
                                r_idea,
                                hypothesis_id=r_cand["hypothesis_id"],
                                session_id=session_id,
                                session_budget=session_budget,
                                daily_cap=daily_cap,
                                hypothesis_cap=hypothesis_cap,
                                parent_trial_id=r_cand.get("parent_trial_id"),
                                iteration=int(r_cand["iteration"]),
                                dataset_category=r_cand["dataset_category"],
                                family_id=r_cand.get("family_id", ""),
                            )
                            next_round.append((r_idea, r_cand, sim_res, ctx_obj))
                        except (StopRequested, BudgetExceeded) as exc:
                            r_cand["status"] = (
                                "STOP_REQUESTED"
                                if isinstance(exc, StopRequested)
                                else "BUDGET_STOP"
                            )
                            r_cand["error"] = str(exc)
                            candidates.append(r_cand)
                            fatal_stop_hit = True
                            break
                        except Exception as exc:
                            next_round.append(
                                (
                                    r_idea,
                                    r_cand,
                                    {
                                        "status": "SIMULATION_ERROR",
                                        "error_detail": str(exc)[:300],
                                    },
                                    ctx_obj,
                                )
                            )
                pending_evals = next_round

            if fatal_stop_hit:
                break

        # Step 6: REVIEW AND LEARN
        self._finalize_reports(
            candidates=candidates,
            session_id=session_id,
            theme=effective_theme,
            gaps=gaps,
        )
        return candidates

    def _finalize_reports(
        self,
        *,
        candidates: list[dict[str, Any]],
        session_id: str,
        theme: str,
        gaps: list[PyramidGap],
    ) -> None:
        self.report_dir.mkdir(parents=True, exist_ok=True)
        candidates.sort(
            key=lambda row: (
                row["status"] == "PASSING_CANDIDATE",
                row["metrics"].get("sharpe") or float("-inf"),
                row["metrics"].get("fitness") or float("-inf"),
            ),
            reverse=True,
        )
        ledger = self._ledger()
        session_trial_count = ledger.counts(session_id)[0] if ledger is not None else 0
        for row in candidates:
            row["session_trial_count"] = session_trial_count

        report_path = self.report_dir / f"research-{session_id}.json"
        report_path.write_text(json.dumps(candidates, indent=2, default=str), encoding="utf-8")

        # Keep only the single best version per hypothesis_id ("No Duplicate Ideas").
        seen_hypotheses: set[str] = set()
        displayable: list[dict[str, Any]] = []
        for row in candidates:
            if row["status"] not in {"PASSING_CANDIDATE", "DRY_RUN_VALIDATED", "OFFLINE_DRAFT"}:
                continue
            hyp_key = str(row.get("hypothesis_id") or row.get("candidate_id"))
            if hyp_key in seen_hypotheses:
                continue
            seen_hypotheses.add(hyp_key)
            displayable.append(row)
        for index, row in enumerate(displayable, start=1):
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
                f"- Pyramid tier: {row.get('pyramid_tier', 'draft')}",
                f"- Dataset category: {row.get('dataset_category') or 'N/A'}",
                f"- Simulations used in this session: {row['session_trial_count']}",
                f"- Submission status: {row['submission_status']}",
                f"- Hypothesis: {row['hypothesis']}",
                f"- Counterparty: {row['counterparty']}",
                f"- Falsification test: {row.get('falsification_test') or 'N/A'}",
                f"- Why not a clone: {row['why_not_a_clone']}",
                "",
                "## Expression and settings",
                "",
                f"`{row['expression']}`",
                "",
                "| Setting | Value |",
                "|---|---|",
                *[f"| {key} | {value} |" for key, value in row["settings"].items()],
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
                "Robustness checks (out-of-sample transfer and plateau checks) must still be "
                "verified manually on WorldQuant BRAIN before submitting.",
            ]
            (self.report_dir / f"candidate-{index}-{session_id}.md").write_text(
                "\n".join(card) + "\n", encoding="utf-8"
            )

        # Write sanitized run summary & ledger exports (for GitHub Actions & repo tracking)
        self.run_log_dir.mkdir(parents=True, exist_ok=True)
        passing = [r for r in candidates if r["status"] == "PASSING_CANDIDATE"]
        summary_lines = [
            f"# Research Run `{session_id}`",
            "",
            f"- **Theme:** {theme}",
            f"- **Timestamp (UTC):** {datetime.now(UTC).isoformat()}",
            f"- **Candidates examined:** {len(candidates)}",
            f"- **Simulations run:** {session_trial_count}",
            f"- **Passing candidates (UNSUBMITTED):** {len(passing)}",
            "",
            (
                "| # | Status | Alpha ID | Sharpe | Fitness | Turnover | "
                "Margin (bps) | Diagnosis | Expression |"
            ),
            "|---:|---|---|---:|---:|---:|---:|---|---|",
        ]
        for idx, row in enumerate(candidates, start=1):
            m = row.get("metrics", {})
            diag = row.get("diagnosis", {}).get("action", row.get("error", "-"))
            expr = str(row.get("expression", "")).replace("|", "\\|")
            summary_lines.append(
                f"| {idx} | {row['status']} | {row.get('alpha_id') or '-'} | "
                f"{m.get('sharpe') if m.get('sharpe') is not None else '-'} | "
                f"{m.get('fitness') if m.get('fitness') is not None else '-'} | "
                f"{m.get('turnover') if m.get('turnover') is not None else '-'} | "
                f"{m.get('margin') if m.get('margin') is not None else '-'} | "
                f"{diag} | `{expr[:80]}` |"
            )
        if gaps:
            summary_lines.extend(["", "## Top Pyramid Gaps", ""])
            for g in gaps[:5]:
                summary_lines.append(
                    f"- **{g.region} D{g.delay} {g.dataset_category}**: "
                    f"confirmed={g.confirmed_count}, draft={g.draft_count}, "
                    f"usable_fields={g.usable_fields} (next: `{g.suggested_theme}`)"
                )
        (self.run_log_dir / f"run-{session_id}.md").write_text(
            "\n".join(summary_lines) + "\n", encoding="utf-8"
        )
        if ledger is not None:
            ledger.write_ledger_artifacts(self.ledger_export_dir)
