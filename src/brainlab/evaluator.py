"""Authoritative alpha evaluation service, structured diagnostics, and multiple-testing gating."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import requests

from .client import BrainClient
from .config import ThresholdsConfig, load_validated_thresholds
from .decisions import (
    Decision,
    EligibilityStatus,
    EvaluationCompleteness,
    InfrastructureStatus,
    ManualSubmissionStatus,
    gate_code_to_failure_code,
    is_correlation_failure_code,
    normalize_correlation_gate_id,
)
from .diagnostics import Diagnosis, diagnose_trial
from .ledger import TrialLedger
from .llm import AlphaIdea
from .research_auditor import deflated_sharpe_ratio_estimate
from .validation import GateResult, evaluate_gates


@dataclass(frozen=True)
class StructuredDiagnosis:
    """Structured quantitative diagnostic replacing generic string summaries."""

    primary_failure_code: str
    secondary_failure_codes: list[str]
    observed_metrics: dict[str, float | None]
    required_thresholds: dict[str, float | int | None]
    missing_metrics: list[str]
    skipped_checks: list[str]
    api_error: bool
    hypothesis_id: str
    parent_trial_id: int | None
    iteration: int
    recommended_action: str
    completeness: str
    family_trial_count: int = 0
    deflated_sharpe_ratio: float | None = None
    dsr_status: str = "INSUFFICIENT_DATA"
    dsr_heuristic_annual_approx: float | None = None
    primary_taxonomy_code: str = "NONE"
    taxonomy_failure_codes: list[str] = field(default_factory=list)
    infrastructure_status: str = InfrastructureStatus.OK.value
    error_detail: str = ""
    summary_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)


@dataclass(frozen=True)
class EvaluationOutcome:
    """Complete result from the shared evaluation service."""

    decision: Decision
    economic_decision: Decision
    completeness: EvaluationCompleteness
    infrastructure_status: InfrastructureStatus
    eligibility_status: EligibilityStatus
    is_eligible: bool
    manual_submission_status: ManualSubmissionStatus
    metrics: dict[str, float | None]
    gates: list[GateResult]
    failed_live_checks: list[str]
    diagnostics: StructuredDiagnosis
    config_hash: str
    family_trial_count: int
    yearly_records: list[dict[str, Any]] = field(default_factory=list)


def _float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _recordset_links(alpha_detail: dict[str, Any]) -> dict[str, str]:
    links: dict[str, str] = {}
    raw = alpha_detail.get("recordsets")
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and item.get("name") and item.get("href"):
                links[str(item["name"])] = str(item["href"])
    elif isinstance(raw, dict):
        for name, href in raw.items():
            if isinstance(href, str):
                links[str(name)] = href
    return links


def extract_yearly_records(recordset: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize BRAIN yearly-stats recordset payload into list of dicts."""
    records = recordset.get("records")
    schema = (recordset.get("schema") or {}).get("properties") or []
    if not isinstance(records, list):
        return []
    if records and isinstance(records[0], dict):
        return records
    names = [str(prop.get("name") or f"col_{idx}") for idx, prop in enumerate(schema)]
    rows: list[dict[str, Any]] = []
    for row in records:
        if isinstance(row, list):
            rows.append(dict(zip(names, row, strict=False)))
    return rows


def compute_max_single_year_pnl_share(yearly_records: list[dict[str, Any]]) -> float | None:
    """Compute max absolute single-year PnL share from yearly recordset rows."""
    pnls = [
        _float_or_none(row.get("pnl") if row.get("pnl") is not None else row.get("returns"))
        for row in yearly_records
    ]
    valid = [abs(p) for p in pnls if p is not None]
    total = sum(valid)
    if total <= 0:
        return None
    return max(valid) / total


def extract_metrics_from_detail(
    alpha_detail: dict[str, Any],
    *,
    yearly_records: list[dict[str, Any]] | None = None,
    self_correlation: float | None = None,
    production_correlation: float | None = None,
) -> dict[str, float | None]:
    """Extract normalized metrics dictionary from a BRAIN alpha detail payload."""
    in_sample = alpha_detail.get("is") or {}
    checks = {
        str(item.get("name", "")).upper(): item
        for item in (in_sample.get("checks") or [])
        if isinstance(item, dict)
    }

    def _check_val(name: str) -> float | None:
        return _float_or_none((checks.get(name) or {}).get("value"))

    max_year_share = compute_max_single_year_pnl_share(yearly_records or [])

    return {
        "sharpe": _float_or_none(in_sample.get("sharpe")),
        "fitness": _float_or_none(in_sample.get("fitness")),
        "turnover": _float_or_none(in_sample.get("turnover")),
        "returns": _float_or_none(in_sample.get("returns")),
        "margin": _float_or_none(in_sample.get("margin")),
        "drawdown": _float_or_none(in_sample.get("drawdown")),
        "sub_universe_sharpe": _check_val("LOW_SUB_UNIVERSE_SHARPE"),
        "recent_sharpe": _check_val("LOW_2Y_SHARPE"),
        "self_correlation": (
            self_correlation if self_correlation is not None else _check_val("SELF_CORRELATION")
        ),
        "production_correlation": (
            production_correlation
            if production_correlation is not None
            else _check_val("PROD_CORRELATION")
        ),
        "max_single_year_pnl_share": max_year_share,
    }


def fetch_evaluation_data(
    client: BrainClient,
    alpha_id: str,
    *,
    category_target: str = "Regular",
    include_correlations: bool = False,
    max_retries: int = 2,
    retry_sleep_seconds: float = 1.0,
) -> dict[str, Any]:
    """Fetch alpha detail, yearly recordset, and optional correlations with bounded retries."""
    detail: dict[str, Any] = {}
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.request("GET", f"/alphas/{alpha_id}")
            detail = resp.json() if resp.content else {}
            break
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(retry_sleep_seconds * (attempt + 1))
    else:
        raise requests.RequestException(
            f"Failed to fetch alpha detail for {alpha_id}: {last_exc}"
        )

    links = _recordset_links(detail)
    yearly_href = links.get("yearly-stats") or f"/alphas/{alpha_id}/recordsets/yearly-stats"
    yearly_records: list[dict[str, Any]] = []
    yearly_fetch_error = ""
    for attempt in range(max_retries + 1):
        try:
            rs_resp = client.request("GET", yearly_href)
            rs = rs_resp.json() if rs_resp.content else {}
            yearly_records = extract_yearly_records(rs)
            if yearly_records:
                yearly_fetch_error = ""
                break
            yearly_fetch_error = "yearly-stats recordset returned empty records"
        except (requests.RequestException, ValueError) as exc:
            yearly_fetch_error = str(exc)
        if attempt < max_retries:
            time.sleep(retry_sleep_seconds * (attempt + 1))

    self_corr: float | None = None
    prod_corr: float | None = None
    if include_correlations:
        try:
            sc_resp = client.request("GET", f"/alphas/{alpha_id}/correlations/self")
            sc_data = sc_resp.json() if sc_resp.content else {}
            self_corr = _float_or_none(sc_data.get("max") if isinstance(sc_data, dict) else sc_data)
        except (requests.RequestException, ValueError):
            self_corr = None
        try:
            pc_resp = client.request("GET", f"/alphas/{alpha_id}/correlations/prod")
            pc_data = pc_resp.json() if pc_resp.content else {}
            prod_corr = _float_or_none(pc_data.get("max") if isinstance(pc_data, dict) else pc_data)
        except (requests.RequestException, ValueError):
            prod_corr = None

    metrics = extract_metrics_from_detail(
        detail,
        yearly_records=yearly_records,
        self_correlation=self_corr,
        production_correlation=prod_corr,
    )
    raw_is = detail.get("is")
    if isinstance(raw_is, dict) and isinstance(raw_is.get("checks"), list):
        platform_checks = list(raw_is["checks"])
    elif isinstance(detail.get("checks"), list):
        platform_checks = list(detail["checks"])
    else:
        platform_checks = []
    return {
        "detail": detail,
        "yearly_records": yearly_records,
        "yearly_fetch_error": yearly_fetch_error,
        "metrics": metrics,
        "platform_checks": platform_checks,
    }


def _required_threshold_snapshot(
    category_target: str, thresholds_cfg: ThresholdsConfig, family_trial_count: int
) -> dict[str, float | int | None]:
    cat = (
        thresholds_cfg.search.powerpool
        if category_target == "PowerPool"
        else thresholds_cfg.search.regular
    )
    mt = thresholds_cfg.search.robustness
    premium = (
        mt.multiple_testing_sharpe_premium
        if family_trial_count >= mt.multiple_testing_trial_count
        else 0.0
    )
    return {
        "sharpe_min": round(cat.sharpe_min + premium, 4),
        "fitness_min": getattr(cat, "fitness_min", None),
        "self_correlation_max": cat.self_correlation_max,
        "production_correlation_max": getattr(cat, "production_correlation_max", None),
        "turnover_min": thresholds_cfg.search.global_gates.turnover_min,
        "turnover_hard_cap": thresholds_cfg.search.global_gates.turnover_hard_cap,
        "margin_min_bps": thresholds_cfg.search.global_gates.margin_min_bps,
        "max_single_year_pnl_share": thresholds_cfg.search.global_gates.max_single_year_pnl_share,
        "multiple_testing_trial_count": mt.multiple_testing_trial_count,
        "multiple_testing_sharpe_premium": premium,
    }


def _classify_failure_action(
    *,
    api_error: bool,
    completeness: EvaluationCompleteness,
    hard_failed: list[GateResult],
    missing_gates: list[GateResult],
    live_failed: list[str],
    idea: AlphaIdea | None,
    metrics: dict[str, float | None],
    gates: list[GateResult],
    iteration: int,
    max_iterations: int,
    thresholds_dict: dict[str, Any],
    error_detail: str,
) -> tuple[Decision, str, str, list[str]]:
    if api_error:
        return (
            Decision.STOP_ERROR,
            "API_ERROR",
            f"API error prevented evaluation: {error_detail or 'unknown error'}",
            [],
        )

    failure_codes = [g.code for g in hard_failed] + [f"LIVE:{c}" for c in live_failed]
    if hard_failed or live_failed:
        primary = failure_codes[0] if failure_codes else "UNKNOWN_FAILURE"
        secondary = failure_codes[1:]
        if any(is_correlation_failure_code(code) for code in failure_codes):
            return (
                Decision.STOP_CORR,
                primary,
                "Correlation ceiling breached; do not parameter-sweep to reduce correlation.",
                secondary,
            )

        if idea is not None:
            diag: Diagnosis = diagnose_trial(
                idea,
                error_detail=error_detail,
                metrics=metrics,
                gates=gates,
                failed_live_checks=live_failed,
                iteration=iteration,
                max_iterations=max_iterations,
                thresholds=thresholds_dict,
            )
            action_text = f"{diag.action}: {diag.reason}"
            if diag.justified_change:
                action_text += f" | Next: {diag.justified_change}"
            if diag.action == "PROMOTE":
                return Decision.PROMOTE, "NONE", action_text, []
            if diag.action == "STOP_CORR":
                return Decision.STOP_CORR, primary, action_text, secondary
            if diag.action in {"STOP_ERROR"}:
                return Decision.STOP_ERROR, primary, action_text, secondary
            if diag.action in {"STOP_WEAK", "STOP_BUDGET", "STOP_REGIME"}:
                return Decision.STOP_WEAK, primary, action_text, secondary
            return Decision.REFINE, primary, action_text, secondary

        viable_floor = float(
            (thresholds_dict.get("search") or {}).get("global", {}).get("viable_sharpe_floor", 0.75)
        )
        sharpe_val = metrics.get("sharpe")
        if sharpe_val is not None and sharpe_val < viable_floor:
            decision = Decision.STOP_WEAK
        else:
            decision = Decision.STOP_WEAK if iteration >= max_iterations else Decision.REFINE
        return (
            decision,
            primary,
            f"Failed mandatory gates ({', '.join(failure_codes)}).",
            secondary,
        )

    if completeness == EvaluationCompleteness.INCOMPLETE_DATA:
        missing_codes = [g.code for g in missing_gates]
        primary = missing_codes[0] if missing_codes else "INCOMPLETE_DATA"
        return (
            Decision.INCOMPLETE_DATA,
            primary,
            f"Missing mandatory gate metrics ({', '.join(missing_codes)}); marked incomplete.",
            missing_codes[1:],
        )

    return (
        Decision.PROMOTE,
        "NONE",
        "All mandatory quantitative, correlation, and platform gates passed.",
        [],
    )


def evaluate_metrics_offline(
    *,
    metrics: dict[str, float | None],
    category_target: str = "Regular",
    thresholds_cfg: ThresholdsConfig | None = None,
    config_hash: str | None = None,
    platform_checks: dict[str, bool | None] | list[dict[str, Any]] | None = None,
    failed_live_checks: list[str] | None = None,
    ledger: TrialLedger | None = None,
    family_id: str = "",
    dataset_category: str = "",
    region: str = "USA",
    family_trial_count: int | None = None,
    hypothesis_id: str = "",
    parent_trial_id: int | None = None,
    iteration: int = 1,
    idea: AlphaIdea | None = None,
    yearly_records: list[dict[str, Any]] | None = None,
    api_error: bool = False,
    error_detail: str = "",
) -> EvaluationOutcome:
    """Authoritative offline/online evaluation logic shared across all entry points."""
    if thresholds_cfg is None:
        thresholds_cfg, resolved_hash = load_validated_thresholds()
    else:
        resolved_hash = config_hash or thresholds_cfg.config_hash()
    thresholds_dict = thresholds_cfg.to_thresholds_dict()

    if family_trial_count is None:
        if ledger is not None:
            resolved_family_count = ledger.count_family_trials(
                family_id=family_id,
                dataset_category=dataset_category,
                region=region,
            )
        else:
            resolved_family_count = 0
    else:
        resolved_family_count = int(family_trial_count)

    platform_dict: dict[str, bool | None] = {}
    live_failed: list[str] = list(failed_live_checks or [])
    if isinstance(platform_checks, dict):
        platform_dict = dict(platform_checks)
    elif isinstance(platform_checks, list):
        name_map = {
            "LOW_SUB_UNIVERSE_SHARPE": "sub_universe_sharpe_check",
            "IS_LADDER_SHARPE": "is_ladder_check",
            "CONCENTRATED_WEIGHT": "concentrated_weight_check",
            "POWER_POOL_CORRELATION": "power_pool_correlation_check",
        }
        for item in platform_checks:
            if not isinstance(item, dict):
                continue
            cname = str(item.get("name") or "").upper()
            norm_corr = normalize_correlation_gate_id(cname)
            canonical_name = norm_corr.value if norm_corr is not None else cname
            res_str = str(item.get("result") or "").upper()
            if (
                res_str in {"FAIL", "FAILED"}
                and canonical_name
                and canonical_name not in live_failed
            ):
                live_failed.append(canonical_name)
            mapped = name_map.get(cname)
            if mapped and res_str in {"PASS", "PASSED", "FAIL", "FAILED"}:
                platform_dict[mapped] = res_str in {"PASS", "PASSED"}

    gates = evaluate_gates(
        metrics,
        category_target,
        thresholds_dict,
        platform_checks=platform_dict,
        family_trial_count=resolved_family_count,
    )

    missing_gates = [g for g in gates if g.hard_gate and g.passed is None]
    hard_failed = [g for g in gates if g.hard_gate and g.passed is False]
    missing_metrics = [
        name
        for name in (
            "sharpe",
            "fitness",
            "turnover",
            "margin",
            "sub_universe_sharpe",
            "self_correlation",
            "production_correlation",
            "max_single_year_pnl_share",
        )
        if metrics.get(name) is None
    ]
    skipped_checks = [g.code for g in gates if g.passed is None]

    if api_error:
        completeness = EvaluationCompleteness.API_ERROR
    elif missing_gates:
        completeness = EvaluationCompleteness.INCOMPLETE_DATA
    else:
        completeness = EvaluationCompleteness.COMPLETE

    dsr: float | None = None
    dsr_status = "INSUFFICIENT_DATA"
    dsr_heuristic: float | None = None
    sharpe_val = metrics.get("sharpe")
    if sharpe_val is not None and yearly_records:
        # Annual summary rows lack daily return series, skewness, and kurtosis.
        # Never fabricate an exact DSR from annual summaries; store only an explicitly
        # labeled heuristic approximation and keep deflated_sharpe_ratio=None.
        n_obs_approx = max(len(yearly_records) * 252, 252)
        dsr_heuristic = round(
            deflated_sharpe_ratio_estimate(
                sharpe_val,
                n_trials=max(resolved_family_count, 1),
                n_obs=n_obs_approx,
            ),
            4,
        )
        dsr_status = "HEURISTIC_ANNUAL_APPROX_ONLY"

    max_iters = thresholds_cfg.search.max_simulations_per_hypothesis
    decision, primary_code, recommended_action, secondary_codes = _classify_failure_action(
        api_error=api_error,
        completeness=completeness,
        hard_failed=hard_failed,
        missing_gates=missing_gates,
        live_failed=live_failed,
        idea=idea,
        metrics=metrics,
        gates=gates,
        iteration=iteration,
        max_iterations=max_iters,
        thresholds_dict=thresholds_dict,
        error_detail=error_detail,
    )

    infra_status = InfrastructureStatus.API_ERROR if api_error else InfrastructureStatus.OK
    is_eligible = (
        decision == Decision.PROMOTE
        and completeness == EvaluationCompleteness.COMPLETE
        and infra_status == InfrastructureStatus.OK
    )
    eligibility_status = (
        EligibilityStatus.ELIGIBLE if is_eligible else EligibilityStatus.INELIGIBLE
    )
    req_thresholds = _required_threshold_snapshot(
        category_target, thresholds_cfg, resolved_family_count
    )

    taxonomy_codes: list[str] = []
    if primary_code != "NONE":
        for raw_code in [primary_code, *secondary_codes]:
            mapped_tax = gate_code_to_failure_code(raw_code)
            if mapped_tax not in taxonomy_codes:
                taxonomy_codes.append(mapped_tax)
    primary_taxonomy = taxonomy_codes[0] if taxonomy_codes else "NONE"

    summary_parts = [
        f"decision={decision.value}",
        f"completeness={completeness.value}",
        f"infra={infra_status.value}",
        f"primary={primary_code}",
    ]
    if missing_metrics:
        summary_parts.append(f"missing={','.join(missing_metrics)}")
    if secondary_codes:
        summary_parts.append(f"secondary={','.join(secondary_codes)}")
    summary_parts.append(f"family_trials={resolved_family_count}")
    if dsr_heuristic is not None:
        summary_parts.append(f"dsr_heuristic={dsr_heuristic:.4f}({dsr_status})")
    summary_parts.append(f"action={recommended_action}")
    summary_text = " | ".join(summary_parts)

    structured = StructuredDiagnosis(
        primary_failure_code=primary_code,
        secondary_failure_codes=secondary_codes,
        observed_metrics=dict(metrics),
        required_thresholds=req_thresholds,
        missing_metrics=missing_metrics,
        skipped_checks=skipped_checks,
        api_error=api_error,
        hypothesis_id=hypothesis_id,
        parent_trial_id=parent_trial_id,
        iteration=iteration,
        recommended_action=recommended_action,
        completeness=completeness.value,
        family_trial_count=resolved_family_count,
        deflated_sharpe_ratio=dsr,
        dsr_status=dsr_status,
        dsr_heuristic_annual_approx=dsr_heuristic,
        primary_taxonomy_code=primary_taxonomy,
        taxonomy_failure_codes=taxonomy_codes,
        infrastructure_status=infra_status.value,
        error_detail=error_detail,
        summary_text=summary_text,
    )

    return EvaluationOutcome(
        decision=decision,
        economic_decision=decision,
        completeness=completeness,
        infrastructure_status=infra_status,
        eligibility_status=eligibility_status,
        is_eligible=is_eligible,
        manual_submission_status=(
            ManualSubmissionStatus.MANUAL_REVIEW_READY
            if is_eligible
            else ManualSubmissionStatus.UNSUBMITTED
        ),
        metrics=dict(metrics),
        gates=gates,
        failed_live_checks=live_failed,
        diagnostics=structured,
        config_hash=resolved_hash,
        family_trial_count=resolved_family_count,
        yearly_records=list(yearly_records or []),
    )


def evaluate_alpha(
    client: BrainClient,
    alpha_id: str,
    *,
    category_target: str = "Regular",
    thresholds_cfg: ThresholdsConfig | None = None,
    config_hash: str | None = None,
    include_correlations: bool = True,
    ledger: TrialLedger | None = None,
    family_id: str = "",
    dataset_category: str = "",
    region: str = "USA",
    family_trial_count: int | None = None,
    hypothesis_id: str = "",
    parent_trial_id: int | None = None,
    iteration: int = 1,
    idea: AlphaIdea | None = None,
    max_retries: int = 2,
) -> EvaluationOutcome:
    """Fetch alpha stats from BRAIN (with bounded retries) and run authoritative evaluation."""
    try:
        fetched = fetch_evaluation_data(
            client,
            alpha_id,
            category_target=category_target,
            include_correlations=include_correlations,
            max_retries=max_retries,
        )
    except requests.RequestException as exc:
        return evaluate_metrics_offline(
            metrics={},
            category_target=category_target,
            thresholds_cfg=thresholds_cfg,
            config_hash=config_hash,
            ledger=ledger,
            family_id=family_id,
            dataset_category=dataset_category,
            region=region,
            family_trial_count=family_trial_count,
            hypothesis_id=hypothesis_id,
            parent_trial_id=parent_trial_id,
            iteration=iteration,
            idea=idea,
            api_error=True,
            error_detail=str(exc),
        )

    return evaluate_metrics_offline(
        metrics=fetched["metrics"],
        category_target=category_target,
        thresholds_cfg=thresholds_cfg,
        config_hash=config_hash,
        platform_checks=fetched["platform_checks"],
        ledger=ledger,
        family_id=family_id,
        dataset_category=dataset_category,
        region=region,
        family_trial_count=family_trial_count,
        hypothesis_id=hypothesis_id,
        parent_trial_id=parent_trial_id,
        iteration=iteration,
        idea=idea,
        yearly_records=fetched["yearly_records"],
        api_error=False,
        error_detail=fetched.get("yearly_fetch_error", ""),
    )
