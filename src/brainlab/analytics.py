"""Offline research analytics over the SQLite Experiment Ledger."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any

from .config import ThresholdsConfig, load_validated_thresholds
from .decisions import Decision, EvaluationCompleteness, is_promoted_decision, normalize_decision
from .ledger import LOCAL_TIMEZONE, TrialLedger


def _safe_rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 4)


def _avg(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def generate_analytics_report(
    ledger: TrialLedger,
    *,
    thresholds_cfg: ThresholdsConfig | None = None,
    region: str | None = None,
) -> dict[str, Any]:
    """Compute offline research analytics using exact denominators and explicit missingness."""
    if thresholds_cfg is None:
        thresholds_cfg, cfg_hash = load_validated_thresholds()
    else:
        cfg_hash = thresholds_cfg.config_hash()

    sharpe_min = thresholds_cfg.search.regular.sharpe_min
    fitness_min = thresholds_cfg.search.regular.fitness_min
    prod_max = thresholds_cfg.search.regular.production_correlation_max
    daily_cap = thresholds_cfg.search.daily_simulation_cap

    with ledger._lock, ledger._connect() as connection:
        where = "WHERE status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')"
        params: list[Any] = []
        if region:
            where += " AND region = ?"
            params.append(region)
        rows = [
            dict(r)
            for r in connection.execute(
                f"SELECT * FROM simulation_trials {where} ORDER BY trial_id ASC",
                params,
            ).fetchall()
        ]
        hyp_rows = [
            dict(r)
            for r in connection.execute(
                "SELECT * FROM hypotheses" + (" WHERE region = ?" if region else ""),
                params if region else [],
            ).fetchall()
        ]
        from datetime import datetime

        today = datetime.now(LOCAL_TIMEZONE).date().isoformat()
        today_count = int(
            connection.execute(
                "SELECT COUNT(*) FROM simulation_trials "
                "WHERE local_day = ? AND status NOT IN ('BATCH_FALLBACK', 'SUPERSEDED')",
                (today,),
            ).fetchone()[0]
        )

    logical_trials = len(rows)
    unique_hyp_ids = {r["hypothesis_id"] for r in rows if r.get("hypothesis_id")} | {
        h["hypothesis_id"] for h in hyp_rows if h.get("hypothesis_id")
    }
    non_empty_exprs = [
        str(r.get("expression") or "").strip()
        for r in rows
        if str(r.get("expression") or "").strip()
    ]
    unique_exprs = set(non_empty_exprs)

    completed_rows = [
        r
        for r in rows
        if r.get("status") in {"COMPLETED", "COMPLETED_NO_ALPHA_ID"} or r.get("alpha_id")
    ]
    evaluated_rows = [r for r in rows if str(r.get("decision") or "").strip() != ""]

    complete_eval_rows = [
        r
        for r in evaluated_rows
        if r.get("completeness") == EvaluationCompleteness.COMPLETE.value
        or (
            not r.get("completeness")
            and r.get("sharpe") is not None
            and r.get("fitness") is not None
            and r.get("turnover") is not None
            and r.get("production_correlation") is not None
        )
    ]
    incomplete_eval_rows = [
        r
        for r in evaluated_rows
        if r.get("completeness") == EvaluationCompleteness.INCOMPLETE_DATA.value
        or normalize_decision(r.get("decision")) == Decision.INCOMPLETE_DATA
    ]
    api_failed_rows = [
        r
        for r in rows
        if r.get("completeness") == EvaluationCompleteness.API_ERROR.value
        or r.get("status") == "FAILED"
        or normalize_decision(r.get("decision")) == Decision.STOP_ERROR
    ]

    sharpe_checked = [r for r in rows if r.get("sharpe") is not None]
    sharpe_passed = [r for r in sharpe_checked if float(r["sharpe"]) >= sharpe_min]

    fitness_checked = [r for r in rows if r.get("fitness") is not None]
    fitness_passed = [r for r in fitness_checked if float(r["fitness"]) >= fitness_min]

    joint_checked = [
        r for r in rows if r.get("sharpe") is not None and r.get("fitness") is not None
    ]
    joint_passed = [
        r
        for r in joint_checked
        if float(r["sharpe"]) >= sharpe_min and float(r["fitness"]) >= fitness_min
    ]

    # Never treat missing ProdCorr as 0, and never classify unrequested checks as passing.
    corr_requested = [
        r
        for r in rows
        if r.get("production_correlation") is not None
        or r.get("self_correlation") is not None
        or r.get("completeness") == EvaluationCompleteness.COMPLETE.value
    ]
    corr_completed = [r for r in rows if r.get("production_correlation") is not None]
    corr_failed = [
        r
        for r in corr_completed
        if float(r["production_correlation"]) >= prod_max
        or normalize_decision(r.get("decision")) == Decision.STOP_CORR
    ]

    failure_dist: Counter[str] = Counter()
    for r in evaluated_rows:
        dec = normalize_decision(r.get("decision")).value
        if not is_promoted_decision(dec):
            diag_raw = r.get("diagnostics_json") or "{}"
            primary = dec
            try:
                diag_obj = json.loads(diag_raw)
                if isinstance(diag_obj, dict) and diag_obj.get("primary_failure_code"):
                    primary = f"{dec}:{diag_obj['primary_failure_code']}"
            except Exception:
                pass
            failure_dist[primary] += 1

    regional_acc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dataset_acc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        regional_acc[str(r.get("region") or "UNKNOWN")].append(r)
        key = f"{r.get('dataset_category') or 'UNSPECIFIED'}|{r.get('family_id') or '-'}"
        dataset_acc[key].append(r)

    regional_stats = {}
    for reg, items in sorted(regional_acc.items()):
        sharpes = [float(x["sharpe"]) for x in items if x.get("sharpe") is not None]
        reg_corr_done = [x for x in items if x.get("production_correlation") is not None]
        reg_corr_fail = [x for x in reg_corr_done if float(x["production_correlation"]) >= prod_max]
        regional_stats[reg] = {
            "logical_trials": len(items),
            "completed_simulations": sum(1 for x in items if x.get("alpha_id")),
            "promoted": sum(1 for x in items if is_promoted_decision(x.get("decision"))),
            "avg_sharpe": _avg(sharpes),
            "correlation_checks_completed": len(reg_corr_done),
            "correlation_failure_rate": _safe_rate(len(reg_corr_fail), len(reg_corr_done)),
        }

    dataset_family_stats = {}
    for key, items in sorted(dataset_acc.items()):
        sharpes = [float(x["sharpe"]) for x in items if x.get("sharpe") is not None]
        dataset_family_stats[key] = {
            "logical_trials": len(items),
            "completed_simulations": sum(1 for x in items if x.get("alpha_id")),
            "promoted": sum(1 for x in items if is_promoted_decision(x.get("decision"))),
            "avg_sharpe": _avg(sharpes),
        }

    iterations = [int(r.get("iteration") or 1) for r in rows]
    iter_dist = dict(sorted(Counter(iterations).items()))

    baseline_rows = [r for r in rows if int(r.get("iteration") or 1) <= 1]
    refinement_rows = [r for r in rows if int(r.get("iteration") or 1) > 1]

    def _cohort_summary(cohort: list[dict[str, Any]]) -> dict[str, Any]:
        sharpes = [float(x["sharpe"]) for x in cohort if x.get("sharpe") is not None]
        promoted = sum(1 for x in cohort if is_promoted_decision(x.get("decision")))
        return {
            "logical_trials": len(cohort),
            "completed_simulations": sum(1 for x in cohort if x.get("alpha_id")),
            "promoted": promoted,
            "promotion_rate": _safe_rate(promoted, len(cohort)),
            "avg_sharpe": _avg(sharpes),
        }

    total_http = sum(int(r.get("http_attempts") or 0) for r in rows)
    total_accepted = sum(int(r.get("platform_accepted") or 0) for r in rows)
    dup_count = max(len(non_empty_exprs) - len(unique_exprs), 0)

    return {
        "config_hash": cfg_hash,
        "region_filter": region,
        "unique_hypotheses": len(unique_hyp_ids),
        "unique_expressions": len(unique_exprs),
        "unique_logical_trials": logical_trials,
        "completed_simulations": len(completed_rows),
        "evaluation_completion_rate": _safe_rate(len(complete_eval_rows), logical_trials),
        "sharpe_pass_rate": _safe_rate(len(sharpe_passed), len(sharpe_checked)),
        "fitness_pass_rate": _safe_rate(len(fitness_passed), len(fitness_checked)),
        "joint_sharpe_fitness_pass_rate": _safe_rate(len(joint_passed), len(joint_checked)),
        "correlation_checks_requested": len(corr_requested),
        "correlation_checks_completed": len(corr_completed),
        "correlation_failure_rate_among_checked": _safe_rate(len(corr_failed), len(corr_completed)),
        "failure_distribution": dict(failure_dist),
        "regional_statistics": regional_stats,
        "dataset_family_statistics": dataset_family_stats,
        "iteration_depth": {
            "max_iteration": max(iterations) if iterations else 0,
            "avg_iteration": _avg([float(i) for i in iterations]),
            "distribution": iter_dist,
        },
        "baseline_vs_refinement_performance": {
            "baseline": _cohort_summary(baseline_rows),
            "refinement": _cohort_summary(refinement_rows),
        },
        "duplicate_expression_rate": _safe_rate(dup_count, len(non_empty_exprs)),
        "missing_data_rate": _safe_rate(len(incomplete_eval_rows), len(evaluated_rows)),
        "budget_consumption": {
            "total_logical_trials": logical_trials,
            "total_http_attempts": total_http,
            "total_platform_accepted": total_accepted,
            "today_logical_trials": today_count,
            "daily_cap": daily_cap,
            "daily_remaining": max(daily_cap - today_count, 0),
        },
        "incomplete_and_failed_api_evaluations": {
            "incomplete_evaluations": len(incomplete_eval_rows),
            "api_failed_evaluations": len(api_failed_rows),
        },
    }
