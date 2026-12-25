"""Step 4: Diagnose, Don't Brute-Force — single-step failure diagnosis and stopping rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from brainlab.config import load_validated_thresholds
from brainlab.llm import AlphaIdea
from brainlab.validation import GateResult


@dataclass(frozen=True)
class Diagnosis:
    action: str
    reason: str
    justified_change: str = ""


_NEUTRALIZATION_LADDER = ["MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY"]


def diagnose_trial(
    idea: AlphaIdea,
    *,
    error_detail: str = "",
    metrics: dict[str, float | None] | None = None,
    gates: list[GateResult] | None = None,
    failed_live_checks: list[str] | None = None,
    iteration: int = 1,
    max_iterations: int = 6,
    thresholds: dict[str, Any] | None = None,
) -> Diagnosis:
    """Inspect real errors or metrics and return at most one justified diagnostic step or STOP."""
    if error_detail:
        if iteration >= max_iterations:
            return Diagnosis(
                "STOP_BUDGET",
                f"Simulation error after {iteration} attempts: {error_detail}",
            )
        low = error_detail.lower()
        if "incompatible unit" in low:
            return Diagnosis(
                "FIX_UNIT_OR_TYPE",
                f"Unit mismatch on BRAIN: {error_detail}",
                "Wrap each distinct field operand inside rank() or zscore() "
                "before add/subtract so all inputs are UNITLESS.",
            )
        if "vector" in low or "matrix" in low or "vec_" in low:
            return Diagnosis(
                "FIX_UNIT_OR_TYPE",
                f"Field type mismatch on BRAIN: {error_detail}",
                "Wrap VECTOR fields in vec_avg() and never apply vec_* to MATRIX fields.",
            )
        if "syntax" in low or "group" in low or "operator" in low or "argument" in low:
            return Diagnosis(
                "FIX_UNIT_OR_TYPE",
                f"FastExpr syntax/argument error: {error_detail}",
                "Fix the operator signature/arguments according to operator_catalog.definition.",
            )
        return Diagnosis("STOP_ERROR", f"Non-recoverable simulation error: {error_detail}")

    metrics = metrics or {}
    gates = gates or []
    live_failed = [item.strip() for item in (failed_live_checks or []) if str(item).strip()]
    live_upper = {item.upper() for item in live_failed}
    hard_failed = [g for g in gates if g.hard_gate and g.passed is not True]
    if gates and not hard_failed and not live_failed:
        return Diagnosis(
            "PROMOTE", "All hard quantitative, correlation, and platform gates passed."
        )

    if iteration >= max_iterations:
        failed_codes = ", ".join([*(g.code for g in hard_failed), *live_failed]) or "unknown"
        return Diagnosis(
            "STOP_BUDGET",
            f"Reached max {max_iterations} trials; remaining failures: {failed_codes}.",
        )

    sharpe = metrics.get("sharpe")
    fitness = metrics.get("fitness")
    turnover = metrics.get("turnover")
    margin = metrics.get("margin")
    self_corr = metrics.get("self_correlation")
    prod_corr = metrics.get("production_correlation")
    year_share = metrics.get("max_single_year_pnl_share")

    if thresholds is None:
        thresholds = load_validated_thresholds()[0].to_thresholds_dict()
    search = thresholds.get("search", {})
    global_cfg = search.get("global", {})
    cat_key = idea.category_target.lower()
    cat_cfg = search.get(cat_key, {}) or search.get("regular", {})
    self_max = float(cat_cfg["self_correlation_max"])
    prod_max = float(cat_cfg.get("production_correlation_max", 0.60))
    sharpe_min = float(cat_cfg["sharpe_min"])
    tvr_cap = float(global_cfg["turnover_hard_cap"])
    year_cap = float(global_cfg["max_single_year_pnl_share"])
    decay_max = int(global_cfg["decay_max"])
    margin_min = float(global_cfg["margin_min_bps"])
    viable_sharpe_floor = float(global_cfg.get("viable_sharpe_floor", 0.75))

    # Guardrail: Never tune parameters to reduce correlation.
    if self_corr is not None and self_corr >= self_max:
        return Diagnosis(
            "STOP_CORR",
            f"Self-correlation too high ({self_corr} >= {self_max}); "
            "stop without tuning parameters.",
        )
    if cat_key != "powerpool" and prod_corr is not None and prod_corr >= prod_max:
        return Diagnosis(
            "STOP_CORR",
            f"Production correlation too high ({prod_corr} >= {prod_max}); "
            "stop without tuning parameters.",
        )

    # Guardrail: Never patch terms to fix a single crisis year.
    if year_share is not None and year_share > year_cap:
        return Diagnosis(
            "STOP_REGIME",
            f"Single-year PnL concentration ({year_share:.2f} > {year_cap:.2f}); "
            "stop regime-dependent idea.",
        )

    # Inverted strong signal: flip sign (and smooth if turnover is extreme).
    if sharpe is not None and sharpe <= -0.95 and iteration == 1:
        if turnover is not None and turnover >= 0.60:
            return Diagnosis(
                "REFINE_ONE_SETTING",
                f"Strong inverted Sharpe ({sharpe:.2f}) with high turnover ({turnover:.2f}).",
                "Negate and smooth: multiply(-1, ts_mean(..., 10)) with decay=5.",
            )
        return Diagnosis(
            "REFINE_ONE_SETTING",
            f"Strong negative Sharpe ({sharpe:.2f}) suggests inverted sign convention.",
            "Negate the outer expression (-1 * (...)) and verify economic expected_sign alignment.",
        )

    if sharpe is not None and sharpe < viable_sharpe_floor:
        return Diagnosis(
            "STOP_WEAK",
            f"Baseline signal too weak (Sharpe={sharpe:.2f} < {viable_sharpe_floor:.2f}); "
            "not feasible.",
        )

    # Turnover / fitness / margin refinement on viable signals (Sharpe >= viable_sharpe_floor)
    if turnover is not None and turnover >= tvr_cap:
        if turnover >= 0.60 and "ts_mean(" not in idea.expression:
            return Diagnosis(
                "REFINE_ONE_SETTING",
                f"High turnover {turnover:.3f} >= {tvr_cap:.2f} (Sharpe={sharpe}).",
                "Wrap expression in ts_mean(..., 10) and set settings.decay=5 to cut turnover.",
            )
        if idea.settings.decay < decay_max:
            next_decay = min(decay_max, max(3, idea.settings.decay + 2))
            return Diagnosis(
                "REFINE_ONE_SETTING",
                f"Turnover {turnover:.3f} >= {tvr_cap:.2f} cap on viable signal (Sharpe={sharpe}).",
                f"Increase settings.decay from {idea.settings.decay} to {next_decay} only.",
            )
        return Diagnosis(
            "REFINE_ONE_SETTING",
            f"Turnover {turnover:.3f} >= {tvr_cap:.2f} cap with decay={idea.settings.decay}.",
            "Wrap the main expression in ts_mean(..., 5) to reduce daily turnover.",
        )

    failed_codes = {g.code for g in hard_failed}
    if (
        "SUB_UNIVERSE_SHARPE" in failed_codes
        or "SUB_UNIVERSE_SHARPE_RATIO" in failed_codes
        or "CONCENTRATED_WEIGHT" in failed_codes
    ):
        cur_neut = idea.settings.neutralization
        if cur_neut in _NEUTRALIZATION_LADDER:
            idx = _NEUTRALIZATION_LADDER.index(cur_neut)
            if idx + 1 < len(_NEUTRALIZATION_LADDER):
                nxt = _NEUTRALIZATION_LADDER[idx + 1]
                return Diagnosis(
                    "REFINE_ONE_SETTING",
                    f"Failed {','.join(sorted(failed_codes))} under {cur_neut} neutralization.",
                    f"Change settings.neutralization from {cur_neut} to {nxt} only.",
                )
        if idea.settings.truncation > 0.01:
            return Diagnosis(
                "REFINE_ONE_SETTING",
                "Weight concentration or sub-universe check failed.",
                "Lower settings.truncation to 0.01 only.",
            )

    if margin is not None and margin < margin_min and idea.settings.decay < decay_max:
        next_decay = min(decay_max, idea.settings.decay + 2)
        return Diagnosis(
            "REFINE_ONE_SETTING",
            f"Margin {margin:.2f} bps < {margin_min} bps.",
            f"Increase settings.decay from {idea.settings.decay} to {next_decay} for margin.",
        )

    if any(code.startswith("LOW_ROBUST_UNIVERSE") for code in live_upper) and (
        sharpe is not None and sharpe >= sharpe_min
    ):
        return Diagnosis(
            "REFINE_ONE_SETTING",
            f"Failed Robust Universe check(s) ({', '.join(sorted(live_upper))}) "
            f"despite Sharpe={sharpe:.2f}.",
            "Concentrate weights into liquid core stocks (e.g. rank(cap) or "
            "power(rank(adv20), 2)) or test an uncrowded institutional/analyst dataset.",
        )

    if "LOW_ASI_JPN_SHARPE" in live_upper and (sharpe is not None and sharpe >= sharpe_min):
        return Diagnosis(
            "REFINE_ONE_SETTING",
            f"Failed ASI Japan sub-region Sharpe check (Sharpe={sharpe:.2f}).",
            "Apply country-level neutralization/ranking (group_rank(..., country) or "
            "COUNTRY neutralization) or switch to fields with broader Japan coverage.",
        )

    # Viable Sharpe or low fitness: let Checker AI apply one structural fix.
    if sharpe is not None and sharpe >= viable_sharpe_floor:
        combined_fails = sorted(failed_codes | live_upper)
        return Diagnosis(
            "REFINE_ONE_SETTING",
            f"Promising signal (Sharpe={sharpe:.2f}, Fitness={fitness}) failed "
            f"{', '.join(combined_fails)}; refine structure orthogonally.",
            "Apply one justified structural improvement (peer group_rank/group_neutralize or "
            "multi-horizon ts_delta/ts_mean) using the Checker AI.",
        )

    return Diagnosis(
        "STOP_WEAK",
        f"Candidate failed {', '.join(g.code for g in hard_failed)} with no single justified fix.",
    )


def apply_deterministic_refinement(idea: AlphaIdea, diagnosis: Diagnosis) -> AlphaIdea | None:
    """Apply simple deterministic setting/sign fixes locally without wasting an LLM call."""
    change = diagnosis.justified_change
    data = idea.model_dump(by_alias=True)

    if "Negate and smooth:" in change:
        expr = idea.expression
        if "ts_mean(" not in expr:
            expr = f"ts_mean({expr}, 10)"
        data["expression"] = f"multiply(-1, {expr})"
        data["settings"]["decay"] = 5
        return AlphaIdea.model_validate(data)

    if "Negate the outer expression" in change:
        data["expression"] = f"multiply(-1, {idea.expression})"
        return AlphaIdea.model_validate(data)

    if "ts_mean(..., 10) and set settings.decay=5" in change:
        data["expression"] = f"ts_mean({idea.expression}, 10)"
        data["settings"]["decay"] = 5
        return AlphaIdea.model_validate(data)

    if "Increase settings.decay from" in change:
        for val in (5, 4, 3, 2):
            if f"to {val}" in change:
                data["settings"]["decay"] = val
                return AlphaIdea.model_validate(data)

    if "Change settings.neutralization from" in change:
        for neut in ("SUBINDUSTRY", "INDUSTRY", "SECTOR"):
            if f"to {neut}" in change:
                data["settings"]["neutralization"] = neut
                return AlphaIdea.model_validate(data)

    if "settings.truncation to 0.01" in change:
        data["settings"]["truncation"] = 0.01
        return AlphaIdea.model_validate(data)

    if "ts_mean(..., 5)" in change:
        data["expression"] = f"ts_mean({idea.expression}, 5)"
        return AlphaIdea.model_validate(data)

    return None
