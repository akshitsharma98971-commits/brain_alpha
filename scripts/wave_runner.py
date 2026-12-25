"""Batch multi-sim wave runner with live gate, SelfCorr, and ProdCorr verification."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import requests

from brainlab.agent_workflow import (
    _context_for_idea,
    _parse_submissions,
    _used_field_ids_from_ledger,
)
from brainlab.catalog import CatalogStore
from brainlab.client import BrainClient
from brainlab.config import ThresholdsConfig, load_settings, load_validated_thresholds
from brainlab.decisions import Decision
from brainlab.evaluator import (
    EvaluationOutcome,
    evaluate_metrics_offline,
)
from brainlab.ledger import TrialLedger
from brainlab.llm import AlphaIdea
from brainlab.pyramid import find_pyramid_gaps
from brainlab.research import (
    DEFAULT_REPORT_DIR,
    ResearchRunner,
    _build_candidate_dict,
    _evaluation_data,
    _failed_live_checks,
    _infer_dataset_category,
    _number,
)
from brainlab.simulator import BrainSimulator, SimulationTask
from brainlab.validation import auto_repair_idea, validate_idea

_TRANSIENT_ERRORS = ("NameResolutionError", "Failed to resolve", "ConnectionError")


def _make_thresholds(
    prod_corr_max: float | None = None,
    daily_cap: int | None = None,
    *,
    turnover_cap: float | None = None,
    allow_budget_override: bool = False,
) -> tuple[ThresholdsConfig, str, dict[str, Any]]:
    """Load authoritative config/thresholds.yaml with optional validated overrides."""
    thresholds_cfg, cfg_hash = load_validated_thresholds(
        prod_corr_max=prod_corr_max,
        daily_cap=daily_cap,
        turnover_cap=turnover_cap,
        allow_budget_override=allow_budget_override,
    )
    return thresholds_cfg, cfg_hash, thresholds_cfg.to_thresholds_dict()


def _poll_fast(client: BrainClient, path: str, max_wait_s: float = 65.0) -> dict[str, Any]:
    """Poll a BRAIN async check/correlation endpoint honoring Location and Retry-After."""
    deadline = time.monotonic() + max_wait_s
    target = path
    while time.monotonic() < deadline:
        try:
            resp = client.request("GET", target)
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 429:
                ra = exc.response.headers.get("Retry-After")
                time.sleep(max(float(ra or 15.0), 10.0))
                continue
            return {}
        except Exception:
            return {}

        loc = resp.headers.get("Location")
        retry_hdr = resp.headers.get("Retry-After")
        if resp.status_code == 200 and not loc and not retry_hdr and resp.content:
            try:
                data = resp.json()
                return data if isinstance(data, dict) else {"value": data}
            except Exception:
                return {}
        if resp.status_code not in (200, 202, 429):
            return {}
        if loc:
            target = loc
        wait = 2.0
        if retry_hdr:
            try:
                wait = max(1.5, min(float(retry_hdr), 15.0))
            except ValueError:
                wait = 2.0
        time.sleep(wait)
    return {}


def _quick_detail(client: BrainClient, alpha_id: str) -> dict[str, float | None]:
    """Fetch basic IS summary metrics from `/alphas/{alpha_id}` with 401/429 retries."""
    detail: dict[str, Any] = {}
    for attempt in range(5):
        try:
            resp = client.request("GET", f"/alphas/{alpha_id}")
            detail = resp.json() if (resp.status_code == 200 and resp.content) else {}
            break
        except requests.HTTPError as exc:
            code = exc.response.status_code if exc.response is not None else None
            if code == 429:
                ra = float(exc.response.headers.get("Retry-After") or 12.0)
                time.sleep(min(ra + 1.5, 30.0))
                continue
            if code == 401 and attempt == 0:
                client.login()
                continue
            break
        except Exception:
            break
    return {
        "sharpe": _number(detail, {"sharpe", "sharperatio"}),
        "fitness": _number(detail, {"fitness"}),
        "turnover": _number(detail, {"turnover"}),
        "returns": _number(detail, {"returns", "annualreturn", "return"}),
        "margin": _number(detail, {"margin"}),
        "drawdown": _number(detail, {"drawdown", "maxdrawdown"}),
    }


def _retry_transient_batches(
    simulator: BrainSimulator,
    tasks: list[SimulationTask],
    by_idx: dict[int, dict[str, Any]],
    *,
    session_id: str,
    daily_cap: int,
    hypothesis_cap: int = 6,
    batch_size: int,
    concurrency: int,
) -> None:
    """Retry batch submissions that failed strictly on transient DNS/connection errors."""
    for retry_pass in range(2):
        dns_retry = [
            tasks[idx]
            for idx, res in by_idx.items()
            if not res.get("alpha_id")
            and any(
                marker in str(res.get("error_detail") or res.get("error") or "")
                for marker in _TRANSIENT_ERRORS
            )
        ]
        if not dns_retry:
            return
        print(
            f"Retrying {len(dns_retry)} transient network-failed tasks (pass {retry_pass + 1})...",
            flush=True,
        )
        time.sleep(5.0)
        extra = simulator.simulate_batch(
            dns_retry,
            session_id=session_id,
            session_budget=len(tasks) + len(dns_retry) * 2 + 5,
            daily_cap=daily_cap,
            hypothesis_cap=hypothesis_cap,
            batch_size=batch_size,
            concurrency=concurrency,
            use_multi_sim=True,
        )
        for result in extra:
            by_idx[result["candidate_index"]] = result


def evaluate_wave_candidate_live(
    *,
    client: Any,
    alpha_id: str,
    idea: AlphaIdea,
    thresholds_cfg: ThresholdsConfig,
    config_hash: str,
    ledger: TrialLedger,
    family_id: str = "",
    dataset_category: str = "",
    hypothesis_id: str = "",
    parent_trial_id: int | None = None,
    iteration: int = 1,
) -> tuple[EvaluationOutcome, dict[str, Any]]:
    """Run full live evaluation via research._evaluation_data and shared evaluator."""
    metrics, platform, yearly, raw_check = _evaluation_data(
        client, alpha_id, category_target=idea.category_target
    )
    failed_live = _failed_live_checks(raw_check, category_target=idea.category_target)
    outcome = evaluate_metrics_offline(
        metrics=metrics,
        category_target=idea.category_target,
        thresholds_cfg=thresholds_cfg,
        config_hash=config_hash,
        platform_checks=platform,
        failed_live_checks=failed_live,
        ledger=ledger,
        family_id=family_id,
        dataset_category=dataset_category,
        region=idea.settings.region,
        hypothesis_id=hypothesis_id,
        parent_trial_id=parent_trial_id,
        iteration=iteration,
        idea=idea,
        yearly_records=yearly,
    )
    return outcome, raw_check


def main() -> None:
    """Screen, simulate, evaluate, and log a candidate wave JSON file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates_file", type=Path)
    parser.add_argument(
        "--region",
        default="USA",
        choices=["USA", "CHN", "IND", "ASI", "GLB", "EUR", "KOR", "TWN"],
    )
    parser.add_argument("--theme", default="Low-ProdCorr Research Wave")
    parser.add_argument("--prod-max", type=float, default=None)
    parser.add_argument("--check-sharpe", type=float, default=1.58)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--daily-cap", type=int, default=None)
    parser.add_argument("--turnover-cap", type=float, default=None)
    parser.add_argument("--allow-budget-override", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    db_path = (
        Path("data/catalog.sqlite3")
        if args.region == "USA"
        else Path(f"data/catalog_{args.region.lower()}.sqlite3")
    )
    catalog = CatalogStore(db_path)
    ledger = TrialLedger(Path("data/trials.sqlite3"))
    thresholds_cfg, cfg_hash, cfg = _make_thresholds(
        prod_corr_max=args.prod_max,
        daily_cap=args.daily_cap,
        turnover_cap=args.turnover_cap,
        allow_budget_override=args.allow_budget_override,
    )
    effective_daily_cap = thresholds_cfg.search.daily_simulation_cap
    effective_hyp_cap = thresholds_cfg.search.max_simulations_per_hypothesis
    min_cov = float(cfg["catalog"]["min_field_coverage"])

    raw = json.loads(args.candidates_file.read_text(encoding="utf-8"))
    submissions = _parse_submissions(raw)
    used_ids = _used_field_ids_from_ledger(ledger, limit=150)

    screened: list[tuple[int, AlphaIdea, dict[str, Any], Any, Any]] = []
    rejected_static: list[dict[str, Any]] = []
    for idx, sub in enumerate(submissions, start=1):
        idea = sub.idea
        hyp_id = sub.hypothesis_id or str(uuid4())
        ctx = _context_for_idea(
            catalog,
            idea,
            theme=args.theme,
            used_field_ids=used_ids,
            min_coverage=min_cov,
        )
        val = validate_idea(idea, ctx, cfg, ignore_used_fields=True)
        if not val.passed:
            repaired = auto_repair_idea(idea, ctx, cfg, ignore_used_fields=True)
            if repaired is not None:
                idea = repaired
                val = validate_idea(idea, ctx, cfg, ignore_used_fields=True)
        cat_name = _infer_dataset_category(idea, ctx) or idea.dataset_category
        ledger.upsert_hypothesis(
            hypothesis_id=hyp_id,
            theme=args.theme,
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
            status="SCREENING" if val.passed else "REJECTED_STATIC",
        )
        cand = _build_candidate_dict(
            idea=idea,
            theme=args.theme,
            candidate_id=str(uuid4()),
            hypothesis_id=hyp_id,
            dataset_category=cat_name,
            validation_passed=val.passed,
            validation_issues=[issue.__dict__ for issue in val.issues],
            offline=False,
            dry_run=args.dry_run,
            iteration=sub.iteration,
            parent_trial_id=sub.parent_trial_id,
        )
        cand["idea_source"] = "ANTIGRAVITY_WAVE"
        if not val.passed:
            codes = ",".join(issue.code for issue in val.issues)
            print(f"[STATIC FAIL #{idx}] {codes} | {idea.expression}")
            rejected_static.append(cand)
        else:
            screened.append((idx, idea, cand, ctx, sub))

    print(
        f"Static screen: {len(screened)}/{len(submissions)} passed, "
        f"{len(rejected_static)} rejected."
    )
    if args.dry_run or not screened:
        return

    client = BrainClient(load_settings())
    client.login()
    simulator = BrainSimulator(client, ledger=ledger)
    sid = TrialLedger.new_session_id()
    tasks = [
        SimulationTask(
            idea=idea,
            hypothesis_id=cand["hypothesis_id"],
            parent_trial_id=sub.parent_trial_id,
            iteration=sub.iteration,
            dataset_category=cand["dataset_category"],
            family_id=cand.get("family_id", ""),
            candidate_index=i,
        )
        for i, (_idx, idea, cand, _ctx, sub) in enumerate(screened)
    ]

    print(
        f"Submitting {len(tasks)} simulations "
        f"(batch={args.batch_size}, conc={args.concurrency})...",
        flush=True,
    )
    batch_results = simulator.simulate_batch(
        tasks,
        session_id=sid,
        session_budget=len(tasks) + 5,
        daily_cap=effective_daily_cap,
        hypothesis_cap=effective_hyp_cap,
        batch_size=args.batch_size,
        concurrency=args.concurrency,
        use_multi_sim=True,
    )
    by_idx = {res["candidate_index"]: res for res in batch_results}
    _retry_transient_batches(
        simulator,
        tasks,
        by_idx,
        session_id=sid,
        daily_cap=effective_daily_cap,
        batch_size=args.batch_size,
        concurrency=args.concurrency,
    )

    def _no_llm(*_a: Any, **_kw: Any) -> AlphaIdea:
        raise RuntimeError("No external LLM configured for batch wave evaluation.")

    runner = ResearchRunner(
        catalog=catalog,
        generator=_no_llm,
        simulator=simulator,
        brain_client=client,
        report_dir=DEFAULT_REPORT_DIR,
        thresholds=cfg,
    )

    def _eval_one(i: int) -> tuple[int, dict[str, Any], dict[str, Any]]:
        _idx, idea, cand, _ctx, _sub = screened[i]
        sim_res = by_idx.get(i, {"status": "SIMULATION_ERROR", "error": "Missing result"})
        alpha_id = sim_res.get("alpha_id")
        trial_id = sim_res.get("trial_id")
        if not alpha_id:
            err = sim_res.get("error_detail") or sim_res.get("error") or "NO_ALPHA_ID"
            outcome = evaluate_metrics_offline(
                metrics={},
                category_target=idea.category_target,
                thresholds_cfg=thresholds_cfg,
                config_hash=cfg_hash,
                ledger=ledger,
                family_id=cand.get("family_id", ""),
                dataset_category=cand["dataset_category"],
                region=idea.settings.region,
                hypothesis_id=cand["hypothesis_id"],
                parent_trial_id=_sub.parent_trial_id,
                iteration=_sub.iteration,
                idea=idea,
                api_error=True,
                error_detail=str(err)[:200],
            )
            cand["status"] = "SIMULATION_ERROR"
            cand["error"] = str(err)[:200]
            cand["completeness"] = outcome.completeness.value
            cand["diagnosis"] = outcome.diagnostics.to_dict()
            if trial_id:
                ledger.record_evaluation(
                    int(trial_id),
                    metrics={},
                    is_eligible=False,
                    pyramid_tier="draft",
                    decision=outcome.decision.value,
                    diagnosis=outcome.diagnostics.summary_text,
                    completeness=outcome.completeness.value,
                    diagnostics_json=outcome.diagnostics.to_json(),
                    config_hash=cfg_hash,
                    region=idea.settings.region,
                    delay=idea.settings.delay,
                    dataset_category=cand["dataset_category"],
                )
            return i, cand, {}

        qm = _quick_detail(client, str(alpha_id))
        sh = qm.get("sharpe")
        fit = qm.get("fitness")
        to_q = qm.get("turnover")
        mgn_q = qm.get("margin")
        if mgn_q is not None and abs(mgn_q) < 0.1:
            mgn_q = round(mgn_q * 10000.0, 4)

        turnover_hard_cap = thresholds_cfg.search.global_gates.turnover_hard_cap
        run_full = (
            sh is not None
            and sh >= args.check_sharpe
            and fit is not None
            and fit >= thresholds_cfg.search.regular.fitness_min
            and to_q is not None
            and thresholds_cfg.search.global_gates.turnover_min <= to_q < turnover_hard_cap
            and (mgn_q is None or mgn_q >= thresholds_cfg.search.global_gates.margin_min_bps)
        )
        if run_full:
            outcome, raw_check = evaluate_wave_candidate_live(
                client=client,
                alpha_id=str(alpha_id),
                idea=idea,
                thresholds_cfg=thresholds_cfg,
                config_hash=cfg_hash,
                ledger=ledger,
                family_id=cand.get("family_id", ""),
                dataset_category=cand["dataset_category"],
                hypothesis_id=cand["hypothesis_id"],
                parent_trial_id=_sub.parent_trial_id,
                iteration=_sub.iteration,
            )
        else:
            if qm.get("margin") is not None and abs(qm["margin"]) < 0.1:
                qm["margin"] = round(qm["margin"] * 10000.0, 4)
            metrics = {
                **qm,
                "self_correlation": None,
                "production_correlation": None,
                "max_single_year_pnl_share": None,
                "sub_universe_sharpe": None,
                "recent_sharpe": None,
            }
            raw_check = {}
            outcome = evaluate_metrics_offline(
                metrics=metrics,
                category_target=idea.category_target,
                thresholds_cfg=thresholds_cfg,
                config_hash=cfg_hash,
                ledger=ledger,
                family_id=cand.get("family_id", ""),
                dataset_category=cand["dataset_category"],
                region=idea.settings.region,
                hypothesis_id=cand["hypothesis_id"],
                parent_trial_id=_sub.parent_trial_id,
                iteration=_sub.iteration,
                idea=idea,
            )

        cand["metrics"] = outcome.metrics
        cand["failed_live_checks"] = outcome.failed_live_checks
        cand["gates"] = [gate.__dict__ for gate in outcome.gates]
        cand["alpha_id"] = alpha_id
        cand["trial_id"] = trial_id
        cand["completeness"] = outcome.completeness.value
        cand["config_hash"] = outcome.config_hash
        cand["eligibility_status"] = outcome.manual_submission_status.value
        cand["submission_status"] = "UNSUBMITTED"

        passes_strict = outcome.is_eligible
        cand["status"] = (
            "PASSING_CANDIDATE"
            if passes_strict
            else (
                "INCOMPLETE_EVALUATION"
                if outcome.decision == Decision.INCOMPLETE_DATA
                else "REJECTED_GATES"
            )
        )
        cand["pyramid_tier"] = "confirmed" if passes_strict else "draft"
        cand["diagnosis"] = outcome.diagnostics.to_dict()
        cand["checker_verdict"] = (
            "SUBMITTABLE_EXCELLENT"
            if passes_strict
            else (
                "INCOMPLETE_DATA"
                if outcome.decision == Decision.INCOMPLETE_DATA
                else "NEEDS_REFINEMENT"
            )
        )

        if trial_id:
            ledger.record_evaluation(
                int(trial_id),
                metrics=outcome.metrics,
                is_eligible=passes_strict,
                pyramid_tier=cand["pyramid_tier"],
                decision=outcome.decision.value,
                diagnosis=outcome.diagnostics.summary_text,
                completeness=outcome.completeness.value,
                diagnostics_json=outcome.diagnostics.to_json(),
                manual_submission_status=outcome.manual_submission_status.value,
                config_hash=outcome.config_hash,
                region=idea.settings.region,
                delay=idea.settings.delay,
                dataset_category=cand["dataset_category"],
            )
            ledger.update_hypothesis_status(
                cand["hypothesis_id"],
                "VALIDATED" if passes_strict else outcome.decision.value,
            )
        return i, cand, raw_check

    evaluated: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for i in range(len(screened)):
        if i > 0:
            time.sleep(1.1)
        evaluated.append(_eval_one(i))
    evaluated.sort(key=lambda item: -(item[1].get("metrics", {}).get("sharpe") or -999))

    all_cands = [cand for _, cand, _ in evaluated] + rejected_static
    gaps = find_pyramid_gaps(catalog, ledger, region=args.region, delay=1, min_coverage=min_cov)
    runner._finalize_reports(candidates=all_cands, session_id=sid, theme=args.theme, gaps=gaps)

    _, daily_total = ledger.counts(sid)
    print("\n=== SIDE-BY-SIDE WAVE RESULTS ===", flush=True)
    print(f"Session={sid} | TodayTotal={daily_total}", flush=True)
    for _, cand, _ in evaluated:
        metrics = cand.get("metrics", {})
        if not cand.get("alpha_id"):
            print(f"ERR | {cand.get('error')} | {cand['expression'][:75]}")
            continue
        flag = "PASS" if cand["status"] == "PASSING_CANDIDATE" else "FAIL"
        cat_t = cand.get("category_target") or cand.get("idea_category") or "-"
        yr_v = metrics.get("max_single_year_pnl_share")
        yr_str = round(yr_v, 3) if yr_v is not None else None
        print(
            f"{flag:4s} | T{cand.get('trial_id')} | {cand['alpha_id']} | {cat_t:7s} | "
            f"Sh={metrics.get('sharpe')} Fit={metrics.get('fitness')} Ret={metrics.get('returns')} "
            f"TO={metrics.get('turnover')} Mgn={metrics.get('margin')} "
            f"Sub={metrics.get('sub_universe_sharpe')} Self={metrics.get('self_correlation')} "
            f"Prod={metrics.get('production_correlation')} Yr={yr_str} "
            f"| LiveFails={cand.get('failed_live_checks')} | {cand['expression'][:80]}"
        )


if __name__ == "__main__":
    main()
