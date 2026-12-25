"""Single-layer Antigravity alpha workflow (zero external LLM API keys required)."""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from brainlab.catalog import CatalogStore
from brainlab.config import ThresholdsConfig
from brainlab.evaluator import evaluate_metrics_offline
from brainlab.ledger import TrialLedger
from brainlab.llm import OUTPUT_SCHEMA, AlphaIdea, SanitizedResearchContext
from brainlab.principles import get_principles_prompt
from brainlab.pyramid import PyramidGap, find_pyramid_gaps
from brainlab.research import (
    DEFAULT_REPORT_DIR,
    ResearchRunner,
    _build_candidate_dict,
    _evaluation_data,
    _failed_live_checks,
    _infer_dataset_category,
    build_context,
)
from brainlab.simulator import BrainSimulator, SimulationTask
from brainlab.validation import (
    auto_repair_idea,
    load_thresholds,
    validate_idea,
)

__all__ = [
    "AgentCandidateSubmission",
    "build_agent_brief",
    "check_agent_alphas",
    "load_candidates_payload",
    "run_agent_candidates",
    "validate_agent_candidates",
]


class AgentCandidateSubmission(BaseModel):
    """Normalized Antigravity candidate wrapper supporting optional refinement lineage."""

    model_config = ConfigDict(extra="forbid")

    idea: AlphaIdea
    hypothesis_id: str | None = None
    parent_trial_id: int | None = None
    iteration: int = Field(default=1, ge=1, le=20)


def _extract_candidate_items(raw_payload: Any) -> list[dict[str, Any]]:
    if isinstance(raw_payload, list):
        items = raw_payload
    elif isinstance(raw_payload, dict):
        if isinstance(raw_payload.get("ideas"), list):
            items = raw_payload["ideas"]
        elif isinstance(raw_payload.get("candidates"), list):
            items = raw_payload["candidates"]
        else:
            items = [raw_payload]
    else:
        raise ValueError("Candidates payload must be a JSON object or array of AlphaIdea objects.")
    if not items:
        raise ValueError("Candidates payload contains zero ideas.")
    normalized: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each candidate entry must be a JSON object.")
        normalized.append(dict(item))
    return normalized


def _parse_submissions(raw_payload: Any) -> list[AgentCandidateSubmission]:
    """Parse raw JSON payload (list, {'ideas': [...]}, or single dict) into submissions."""
    items = _extract_candidate_items(raw_payload)
    submissions: list[AgentCandidateSubmission] = []
    for item in items:
        if "idea" in item and isinstance(item["idea"], dict):
            submissions.append(AgentCandidateSubmission.model_validate(item))
            continue
        hyp_id = item.pop("hypothesis_id", None)
        parent_trial_id = item.pop("parent_trial_id", None)
        iteration = int(item.pop("iteration", 1) or 1)
        idea = AlphaIdea.model_validate(item)
        submissions.append(
            AgentCandidateSubmission(
                idea=idea,
                hypothesis_id=str(hyp_id) if hyp_id else None,
                parent_trial_id=int(parent_trial_id) if parent_trial_id is not None else None,
                iteration=iteration,
            )
        )
    return submissions


def load_candidates_payload(path: Path) -> Any:
    """Read and parse a JSON candidates file from disk."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read candidates JSON from {path}: {exc}") from exc


_STRUCTURAL_CONDITIONING_FIELDS = frozenset(
    {"cap", "adv20", "returns", "close", "open", "high", "low", "vwap", "volume", "sharesout"}
)


def _used_field_ids_from_ledger(ledger: TrialLedger, *, limit: int = 200) -> list[str]:
    """Collect primary signal field tokens used in past trials to preserve novelty."""
    trials = ledger.recent_trials(limit=limit)
    tokens: set[str] = set()
    for row in trials:
        expr = str(row.get("expression", ""))
        for tok in re.findall(r"\b[a-z][a-z0-9_]{2,}\b", expr):
            if tok not in _STRUCTURAL_CONDITIONING_FIELDS:
                tokens.add(tok)
    return sorted(tokens)


def _context_for_idea(
    catalog: CatalogStore,
    idea: AlphaIdea,
    *,
    theme: str,
    used_field_ids: list[str],
    min_coverage: float,
    journal_summaries: list[str] | None = None,
) -> SanitizedResearchContext:
    """Build a validation context containing every field named by the candidate."""
    fields_by_id: dict[str, dict[str, Any]] = {}
    for fid in idea.fields:
        for row in catalog.search_fields(fid, limit=50):
            if row["id"] == fid:
                fields_by_id[fid] = row
                break
        if fid not in fields_by_id:
            for row in catalog.search_fields(fid, limit=5000):
                if row["id"] == fid:
                    fields_by_id[fid] = row
                    break
    category = idea.dataset_category.strip()
    if category and hasattr(catalog, "search_fields_by_category"):
        for row in catalog.search_fields_by_category(category, min_coverage=min_coverage, limit=60):
            if len(fields_by_id) >= 100:
                break
            fields_by_id.setdefault(row["id"], row)

    if not fields_by_id:
        return build_context(
            catalog,
            theme,
            used_field_ids=used_field_ids,
            dataset_category=category,
            min_coverage=min_coverage,
            journal_summaries=journal_summaries,
        )

    operators = catalog.search_operators(limit=300)
    if not operators:
        raise ValueError("The local catalog has no operators. Run 'brainlab catalog sync' first.")
    selected = list(fields_by_id.values())[:100]
    context_fields = [
        {
            "id": row["id"],
            "dataset": row["dataset_id"],
            "category": row.get("category", ""),
            "subcategory": row.get("subcategory", ""),
            "type": row.get("data_type", ""),
            "coverage": row.get("coverage"),
            "description": row.get("description", ""),
        }
        for row in selected
    ]
    notes = [
        get_principles_prompt(category or str(selected[0].get("category", "")), theme),
        *(journal_summaries or []),
    ]
    return SanitizedResearchContext.model_validate(
        {
            "theme": theme,
            "catalog_fields": context_fields,
            "operator_catalog": operators,
            "used_field_ids": used_field_ids,
            "alpha_metrics": [],
            "journal_summaries": notes[:100],
        }
    )


def build_agent_brief(
    catalog: CatalogStore,
    ledger: TrialLedger,
    *,
    region: str = "USA",
    delay: int = 1,
    category: str = "",
    theme: str = "",
    field_limit: int = 50,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble all local context Antigravity needs to author & refine alphas without LLM APIs."""
    cfg = thresholds or load_thresholds()
    min_cov = float(cfg["catalog"]["min_field_coverage"])
    preferred = [category] if category else None
    gaps: list[PyramidGap] = find_pyramid_gaps(
        catalog,
        ledger,
        region=region,
        delay=delay,
        min_coverage=min_cov,
        preferred_categories=preferred,
    )
    active_gap = gaps[0] if gaps else None
    effective_category = category.strip() or (active_gap.dataset_category if active_gap else "")
    effective_theme = theme.strip() or (
        active_gap.suggested_theme if active_gap else "fundamental quality and drift"
    )
    recent = ledger.recent_trials(limit=20)
    used_ids = _used_field_ids_from_ledger(ledger, limit=200)
    journal_notes = [
        f"T{row['trial_id']} | {row.get('decision') or row.get('status')} | "
        f"Sharpe={row.get('sharpe')} | {row.get('expression', '')[:90]}"
        for row in recent[:15]
    ]
    context = build_context(
        catalog,
        effective_theme,
        used_field_ids=used_ids,
        dataset_category=effective_category,
        min_coverage=min_cov,
        journal_summaries=journal_notes,
    )
    return {
        "mode": "antigravity_single_layer",
        "region": region,
        "delay": delay,
        "dataset_category": effective_category,
        "theme": effective_theme,
        "pyramid_gaps": [
            {
                "region": g.region,
                "delay": g.delay,
                "dataset_category": g.dataset_category,
                "usable_fields": g.usable_fields,
                "underused_fields": g.underused_usable_fields,
                "draft_count": g.draft_count,
                "confirmed_count": g.confirmed_count,
                "priority_score": g.priority_score,
                "suggested_theme": g.suggested_theme,
            }
            for g in gaps[:10]
        ],
        "principles_prompt": get_principles_prompt(effective_category, effective_theme),
        "thresholds": cfg.get("search", {}),
        "catalog_fields": [
            f.model_dump(by_alias=True) for f in context.catalog_fields[: max(1, field_limit)]
        ],
        "operators": [op.model_dump() for op in context.operator_catalog],
        "recent_trials": recent[:15],
        "candidate_schema": OUTPUT_SCHEMA,
    }


def validate_agent_candidates(
    raw_payload: Any,
    *,
    catalog: CatalogStore,
    ledger: TrialLedger,
    thresholds: dict[str, Any] | None = None,
    theme: str = "Antigravity direct research",
) -> list[dict[str, Any]]:
    """Run static FASTEXPR, unit, type, coverage, and complexity checks locally."""
    cfg = thresholds or load_thresholds()
    min_cov = float(cfg["catalog"]["min_field_coverage"])
    submissions = _parse_submissions(raw_payload)
    used_ids = _used_field_ids_from_ledger(ledger, limit=200)
    results: list[dict[str, Any]] = []
    for idx, sub in enumerate(submissions, start=1):
        idea = sub.idea
        context = _context_for_idea(
            catalog,
            idea,
            theme=theme or idea.hypothesis[:120],
            used_field_ids=used_ids,
            min_coverage=min_cov,
        )
        ignore_used = sub.iteration > 1
        val = validate_idea(idea, context, cfg, ignore_used_fields=ignore_used)
        repaired_expr: str | None = None
        if not val.passed:
            repaired = auto_repair_idea(idea, context, cfg, ignore_used_fields=ignore_used)
            if repaired is not None:
                idea = repaired
                val = validate_idea(idea, context, cfg, ignore_used_fields=ignore_used)
                repaired_expr = idea.expression
        results.append(
            {
                "index": idx,
                "hypothesis_id": sub.hypothesis_id,
                "iteration": sub.iteration,
                "passed": val.passed,
                "expression": idea.expression,
                "repaired_expression": repaired_expr,
                "category_target": idea.category_target,
                "dataset_category": _infer_dataset_category(idea, context),
                "operator_count": val.operator_count,
                "field_count": val.field_count,
                "nesting_depth": val.nesting_depth,
                "issues": [issue.__dict__ for issue in val.issues],
            }
        )
    return results


def run_agent_candidates(
    raw_payload: Any,
    *,
    catalog: CatalogStore,
    brain_client: Any,
    ledger: TrialLedger,
    thresholds: dict[str, Any] | None = None,
    report_dir: Path = DEFAULT_REPORT_DIR,
    session_id: str | None = None,
    budget: int | None = None,
    batch_size: int = 10,
    concurrency: int = 6,
    use_multi_sim: bool = True,
    multi_region_check: bool = False,
    dry_run: bool = False,
    auto_refine: bool = False,
    theme: str = "",
    progress_fn: Any = None,
) -> dict[str, Any]:
    """Screen, simulate (multi-sim), and fully evaluate Antigravity-authored candidates."""
    cfg = thresholds or load_thresholds()
    search_cfg = cfg["search"]
    min_cov = float(cfg["catalog"]["min_field_coverage"])
    daily_cap = int(search_cfg["daily_simulation_cap"])
    hypothesis_cap = int(search_cfg["max_simulations_per_hypothesis"])
    session_budget = min(daily_cap, int(budget or search_cfg["session_budget"]))
    sid = session_id or TrialLedger.new_session_id()
    submissions = _parse_submissions(raw_payload)
    used_ids = _used_field_ids_from_ledger(ledger, limit=200)

    simulator = None if dry_run else BrainSimulator(brain_client, ledger=ledger)

    def _no_llm_fallback(*_args: Any, **_kwargs: Any) -> AlphaIdea:
        raise RuntimeError("External LLM generation is disabled in single-layer Antigravity mode.")

    runner = ResearchRunner(
        catalog=catalog,
        generator=_no_llm_fallback,
        simulator=simulator,
        brain_client=brain_client,
        report_dir=report_dir,
        thresholds=cfg,
    )

    candidates: list[dict[str, Any]] = []
    screened: list[tuple[AgentCandidateSubmission, dict[str, Any], SanitizedResearchContext]] = []
    effective_theme = theme.strip() or (
        submissions[0].idea.dataset_category or "Antigravity direct research"
    )

    for sub in submissions:
        idea = sub.idea
        hyp_id = sub.hypothesis_id or str(uuid4())
        item_theme = theme.strip() or idea.hypothesis[:120]
        context = _context_for_idea(
            catalog,
            idea,
            theme=item_theme,
            used_field_ids=used_ids,
            min_coverage=min_cov,
        )
        ignore_used = sub.iteration > 1
        validation = validate_idea(idea, context, cfg, ignore_used_fields=ignore_used)
        if not validation.passed:
            repaired = auto_repair_idea(idea, context, cfg, ignore_used_fields=ignore_used)
            if repaired is not None:
                idea = repaired
                sub = AgentCandidateSubmission(
                    idea=idea,
                    hypothesis_id=hyp_id,
                    parent_trial_id=sub.parent_trial_id,
                    iteration=sub.iteration,
                )
                validation = validate_idea(idea, context, cfg, ignore_used_fields=ignore_used)

        cat_name = _infer_dataset_category(idea, context) or idea.dataset_category
        ledger.upsert_hypothesis(
            hypothesis_id=hyp_id,
            theme=item_theme,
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
            theme=item_theme,
            candidate_id=str(uuid4()),
            hypothesis_id=hyp_id,
            dataset_category=cat_name,
            validation_passed=validation.passed,
            validation_issues=[issue.__dict__ for issue in validation.issues],
            offline=False,
            dry_run=dry_run,
            iteration=sub.iteration,
            parent_trial_id=sub.parent_trial_id,
        )
        cand["idea_source"] = "ANTIGRAVITY_AGENT"
        if dry_run or not validation.passed:
            candidates.append(cand)
            if not validation.passed and progress_fn:
                codes = ", ".join(issue.code for issue in validation.issues)
                progress_fn(f"[Static Reject] ({codes}) {idea.expression}")
        else:
            screened.append((sub, cand, context))

    if screened and simulator is not None:
        tasks = [
            SimulationTask(
                idea=sub.idea,
                hypothesis_id=cand["hypothesis_id"],
                parent_trial_id=sub.parent_trial_id,
                iteration=sub.iteration,
                dataset_category=cand["dataset_category"],
                family_id=cand.get("family_id", ""),
                candidate_index=idx,
            )
            for idx, (sub, cand, _) in enumerate(screened)
        ]
        if progress_fn:
            progress_fn(
                f"[Antigravity Sim] Submitting {len(tasks)} candidate(s) "
                f"(multi_sim={use_multi_sim}, batch_size={batch_size}, "
                f"concurrency={concurrency})..."
            )
        batch_results = simulator.simulate_batch(
            tasks,
            session_id=sid,
            session_budget=session_budget,
            daily_cap=daily_cap,
            hypothesis_cap=hypothesis_cap,
            batch_size=max(1, batch_size),
            concurrency=max(1, concurrency),
            use_multi_sim=use_multi_sim,
        )
        by_idx = {res["candidate_index"]: res for res in batch_results}

        def _eval_idx(item: tuple[int, Any]) -> tuple[Any, ...]:
            idx, (sub, cand, ctx) = item
            sim_res = by_idx.get(
                idx, {"status": "SIMULATION_ERROR", "error": "Missing simulation result"}
            )
            diag, next_idea = runner._evaluate_simulation_outcome(
                idea=sub.idea,
                context=ctx,
                candidate=cand,
                sim_result=sim_res,
                dataset_category=cand["dataset_category"],
                iteration=sub.iteration,
                max_iterations=hypothesis_cap,
            )
            return idx, sub, cand, ctx, diag, next_idea

        workers = min(max(1, concurrency), max(1, len(screened)))
        if workers > 1 and len(screened) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_eval_idx, item) for item in enumerate(screened)]
                evaluated = sorted(
                    (fut.result() for fut in as_completed(futs)),
                    key=lambda row: row[0],
                )
        else:
            evaluated = [_eval_idx(item) for item in enumerate(screened)]

        for _idx, sub, cand, ctx, diag, next_idea in evaluated:
            if next_idea is not None:
                cand["suggested_refinement"] = {
                    "expression": next_idea.expression,
                    "settings": next_idea.settings.model_dump(by_alias=True),
                    "reason": diag.reason,
                }
            if (
                cand["status"] == "PASSING_CANDIDATE"
                and multi_region_check
                and hasattr(simulator, "simulate_region_agnostic")
            ):
                try:
                    ra_res = simulator.simulate_region_agnostic(sub.idea)
                    cand["multi_region"] = ra_res.get("children", [])
                except Exception as exc:
                    cand["multi_region_error"] = str(exc)[:200]
            candidates.append(cand)
            if progress_fn:
                m = cand.get("metrics", {})
                failed = [
                    g["code"]
                    for g in cand.get("gates", [])
                    if g.get("hard_gate") and g.get("passed") is not True
                ]
                progress_fn(
                    f"  -> {cand['status']} | alpha={cand.get('alpha_id') or '-'} | "
                    f"Sharpe={m.get('sharpe')} Fitness={m.get('fitness')} "
                    f"Turnover={m.get('turnover')} Margin={m.get('margin')} "
                    f"ProdCorr={m.get('production_correlation')} | "
                    f"Diag={diag.action}: {diag.reason}"
                    + (f" | Failed={','.join(failed)}" if failed else "")
                )

            # Optional single-step deterministic refinement inside same batch call
            if auto_refine and next_idea is not None and sub.iteration < hypothesis_cap:
                ref_cand = _build_candidate_dict(
                    idea=next_idea,
                    theme=cand["theme"],
                    candidate_id=str(uuid4()),
                    hypothesis_id=cand["hypothesis_id"],
                    dataset_category=cand["dataset_category"],
                    validation_passed=True,
                    validation_issues=[],
                    offline=False,
                    dry_run=False,
                    iteration=sub.iteration + 1,
                    parent_trial_id=cand.get("trial_id"),
                )
                ref_cand["idea_source"] = "ANTIGRAVITY_AUTO_REFINE"
                try:
                    ref_sim = simulator.simulate(
                        next_idea,
                        hypothesis_id=ref_cand["hypothesis_id"],
                        session_id=sid,
                        session_budget=session_budget,
                        daily_cap=daily_cap,
                        hypothesis_cap=hypothesis_cap,
                        parent_trial_id=ref_cand.get("parent_trial_id"),
                        iteration=int(ref_cand["iteration"]),
                        dataset_category=ref_cand["dataset_category"],
                        family_id=ref_cand.get("family_id", ""),
                    )
                    ref_diag, _ = runner._evaluate_simulation_outcome(
                        idea=next_idea,
                        context=ctx,
                        candidate=ref_cand,
                        sim_result=ref_sim,
                        dataset_category=ref_cand["dataset_category"],
                        iteration=int(ref_cand["iteration"]),
                        max_iterations=hypothesis_cap,
                    )
                    candidates.append(ref_cand)
                    if progress_fn:
                        rm = ref_cand.get("metrics", {})
                        progress_fn(
                            f"     [AutoRefine iter={ref_cand['iteration']}] {ref_cand['status']} "
                            f"| alpha={ref_cand.get('alpha_id') or '-'} "
                            f"| Sharpe={rm.get('sharpe')} Diag={ref_diag.action}"
                        )
                except Exception as exc:
                    ref_cand["status"] = "SIMULATION_ERROR"
                    ref_cand["error"] = str(exc)[:300]
                    candidates.append(ref_cand)

    first_region = submissions[0].idea.settings.region
    gaps = find_pyramid_gaps(catalog, ledger, region=first_region, delay=1, min_coverage=min_cov)
    runner._finalize_reports(
        candidates=candidates,
        session_id=sid,
        theme=effective_theme,
        gaps=gaps,
    )
    passing = [row for row in candidates if row["status"] == "PASSING_CANDIDATE"]
    return {
        "session_id": sid,
        "candidates_total": len(candidates),
        "passing_count": len(passing),
        "report_json": str(report_dir / f"research-{sid}.json"),
        "run_summary": str(runner.run_log_dir / f"run-{sid}.md"),
        "candidates": candidates,
    }


def check_agent_alphas(
    alpha_ids: list[str],
    *,
    brain_client: Any,
    category: str = "Regular",
    thresholds: dict[str, Any] | None = None,
    pace_seconds: float = 1.5,
    ledger: TrialLedger | None = None,
) -> list[dict[str, Any]]:
    """Inspect simulated BRAIN alpha IDs using the authoritative evaluation service."""
    cfg = thresholds or load_thresholds()
    thresholds_cfg = ThresholdsConfig.model_validate(cfg)
    results: list[dict[str, Any]] = []
    for idx, raw_id in enumerate(alpha_ids):
        alpha_id = raw_id.strip()
        if not alpha_id:
            continue
        if idx > 0 and pace_seconds > 0:
            time.sleep(pace_seconds)
        metrics, platform_checks, yearly, effective_check = _evaluation_data(
            brain_client, alpha_id, category_target=category
        )
        live_failures = _failed_live_checks(effective_check, category_target=category)
        outcome = evaluate_metrics_offline(
            metrics=metrics,
            category_target=category,
            thresholds_cfg=thresholds_cfg,
            platform_checks=platform_checks,
            failed_live_checks=live_failures,
            ledger=ledger,
            yearly_records=yearly,
        )
        failed_gates = [g.code for g in outcome.gates if g.hard_gate and g.passed is not True]
        results.append(
            {
                "alpha_id": alpha_id,
                "category_target": category,
                "passed": outcome.is_eligible,
                "decision": outcome.decision.value,
                "completeness": outcome.completeness.value,
                "metrics": outcome.metrics,
                "platform_checks": platform_checks,
                "live_failures": outcome.failed_live_checks,
                "failed_gates": failed_gates,
                "yearly_years": len(yearly),
                "gates": [g.__dict__ for g in outcome.gates],
                "diagnostics": outcome.diagnostics.to_dict(),
                "config_hash": outcome.config_hash,
            }
        )
    return results


def run_internal_review_roles(
    idea: AlphaIdea,
    context: SanitizedResearchContext,
    *,
    ledger: TrialLedger | None = None,
    family_id: str = "",
    dataset_category: str = "",
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the 7 internal research review roles deterministically before simulation."""
    from brainlab.principles import validate_economic_hypothesis
    from brainlab.research_auditor import assess_research_similarity, classify_factor_families

    cfg = thresholds or load_thresholds()
    econ_audit = validate_economic_hypothesis(
        {
            "economic_mechanism": idea.hypothesis,
            "economic_motivation": idea.inefficiency,
            "supporting_evidence": idea.inefficiency,
            "counterparty": idea.counterparty,
            "information_source": ", ".join(idea.fields),
            "expected_relationship": idea.expected_sign,
            "expected_horizon": idea.horizon,
            "observable_assumptions": idea.inefficiency,
            "alternative_explanations": ", ".join(idea.known_risks),
            "failure_conditions": idea.failure_conditions,
            "falsification_criteria": idea.falsification_test,
            "data_requirements": ", ".join(idea.fields),
            "research_contribution": idea.why_not_a_clone,
            "related_historical_experiments": family_id or "none_specified",
            "potential_confounders": ", ".join(idea.known_risks),
        },
        min_completeness=0.75,
    )
    math_res = validate_idea(idea, context, cfg, ignore_used_fields=False)
    prior_trials = ledger.recent_trials(limit=100) if ledger is not None else []
    similarity = assess_research_similarity(
        idea.expression,
        idea.hypothesis,
        prior_trials,
        candidate_fields=idea.fields,
    )
    memory_brief = (
        ledger.pre_investigation_brief(
            idea.hypothesis,
            family_id=family_id,
            dataset_category=dataset_category,
            region=idea.settings.region,
        )
        if ledger is not None
        else {"already_investigated": False, "recommendation": "NO_LEDGER"}
    )
    families = classify_factor_families(idea.expression, idea.fields)
    critical_flags: list[str] = []
    if not econ_audit.passed:
        critical_flags.extend(econ_audit.unsupported_claims or econ_audit.missing_fields)
    if not math_res.passed:
        critical_flags.extend(i.code for i in math_res.issues if i.severity == "FAIL")
    if similarity.is_duplicate:
        critical_flags.append(f"DUPLICATE_RESEARCH:{similarity.similarity_level}")

    approved = econ_audit.passed and math_res.passed and not similarity.is_duplicate
    return {
        "approved_for_simulation": approved,
        "roles": {
            "economic_researcher": {
                "passed": econ_audit.passed,
                "completeness_score": econ_audit.completeness_score,
                "compute_justification": econ_audit.compute_justification,
            },
            "dataset_analyst": {
                "fields": idea.fields,
                "field_count": math_res.field_count,
            },
            "mathematical_reviewer": {
                "passed": math_res.passed,
                "operator_count": math_res.operator_count,
                "nesting_depth": math_res.nesting_depth,
                "canonical_expression": math_res.canonical_expression,
                "issues": [i.code for i in math_res.issues],
            },
            "experimental_designer": {
                "family_id": family_id,
                "factor_families": families,
                "category_target": idea.category_target,
            },
            "statistical_reviewer": {
                "prior_family_trials": (
                    ledger.count_family_trials(
                        family_id=family_id,
                        dataset_category=dataset_category,
                        region=idea.settings.region,
                    )
                    if ledger is not None and family_id
                    else 0
                ),
            },
            "critical_reviewer": {
                "is_duplicate": similarity.is_duplicate,
                "similarity_level": similarity.similarity_level,
                "critical_flags": critical_flags,
            },
            "research_archivist": memory_brief,
        },
    }
