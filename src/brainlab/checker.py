"""Independent Checker AI for iterative post-simulation review and refinement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from brainlab.diagnostics import Diagnosis, apply_deterministic_refinement, diagnose_trial
from brainlab.llm import AlphaIdea, SanitizedResearchContext
from brainlab.principles import get_checker_principles_prompt
from brainlab.validation import GateResult, auto_repair_idea, validate_idea


@dataclass(frozen=True)
class CheckerDecision:
    verdict: str  # SUBMITTABLE_EXCELLENT | REFINE | NOT_FEASIBLE
    reason: str
    refined_idea: AlphaIdea | None = None
    diagnosis: Diagnosis | None = None


class AlphaChecker:
    """Checks simulated alphas against submission gates and refines via Checker AI."""

    def __init__(
        self,
        *,
        checker_refiner: Any = None,
        thresholds: dict[str, Any],
    ) -> None:
        self.checker_refiner = checker_refiner
        self.thresholds = thresholds

    def evaluate_and_decide(
        self,
        *,
        idea: AlphaIdea,
        context: SanitizedResearchContext,
        metrics: dict[str, float | None],
        gates: list[GateResult],
        failed_live_checks: list[str] | None = None,
        error_detail: str = "",
        iteration: int = 1,
        max_iterations: int = 6,
    ) -> CheckerDecision:
        """Return SUBMITTABLE_EXCELLENT, REFINE (with next idea), or NOT_FEASIBLE."""
        diag = diagnose_trial(
            idea,
            error_detail=error_detail,
            metrics=metrics,
            gates=gates,
            failed_live_checks=failed_live_checks,
            iteration=iteration,
            max_iterations=max_iterations,
            thresholds=self.thresholds,
        )
        if diag.action == "PROMOTE":
            return CheckerDecision(
                verdict="SUBMITTABLE_EXCELLENT",
                reason=diag.reason,
                diagnosis=diag,
            )

        if diag.action not in {"FIX_UNIT_OR_TYPE", "REFINE_ONE_SETTING"}:
            return CheckerDecision(
                verdict="NOT_FEASIBLE",
                reason=diag.reason,
                diagnosis=diag,
            )

        # Deterministic sign / decay / neutralization / smoothing refinement first.
        refined = apply_deterministic_refinement(idea, diag)

        # Otherwise ask the independent Checker AI API to diagnose & refine the expression.
        if refined is None and self.checker_refiner is not None:
            failed_summary = ", ".join(
                f"{g.code}(actual={g.actual}, threshold={g.threshold})"
                for g in gates
                if g.hard_gate and g.passed is not True
            )
            checker_guide = get_checker_principles_prompt(
                idea.dataset_category or idea.category_target
            )
            prompt_diag = (
                f"{checker_guide}\n"
                f"Iteration {iteration}/{max_iterations}. Metrics: "
                f"Sharpe={metrics.get('sharpe')}, Fitness={metrics.get('fitness')}, "
                f"Turnover={metrics.get('turnover')}, Margin_bps={metrics.get('margin')}, "
                f"SelfCorr={metrics.get('self_correlation')}, "
                f"ProdCorr={metrics.get('production_correlation')}, "
                f"SingleYearShare={metrics.get('max_single_year_pnl_share')}. "
                f"Failed gates: {failed_summary or diag.reason}. "
                f"Guidance: {diag.justified_change}. "
                "NEVER tweak parameters to lower ProdCorr; improve economic signal quality, "
                "smoothing, or peer neutralization cleanly (<=8 ops, <=4 fields)."
            )
            try:
                refined = self.checker_refiner(context, idea, prompt_diag)
            except Exception:
                refined = None

        if refined is None:
            return CheckerDecision(
                verdict="NOT_FEASIBLE",
                reason=f"No valid refinement produced for: {diag.reason}",
                diagnosis=diag,
            )

        # Ensure the refined expression isn't identical to the failed one and passes static checks.
        if (
            refined.expression.strip() == idea.expression.strip()
            and refined.settings == idea.settings
        ):
            return CheckerDecision(
                verdict="NOT_FEASIBLE",
                reason="Refinement produced an identical expression and settings; stopping.",
                diagnosis=diag,
            )

        val = validate_idea(refined, context, self.thresholds, ignore_used_fields=True)
        if not val.passed:
            repaired = auto_repair_idea(refined, context, self.thresholds, ignore_used_fields=True)
            if repaired is None:
                return CheckerDecision(
                    verdict="NOT_FEASIBLE",
                    reason="Refined idea failed static type/unit validation.",
                    diagnosis=diag,
                )
            refined = repaired

        return CheckerDecision(
            verdict="REFINE",
            reason=diag.reason,
            refined_idea=refined,
            diagnosis=diag,
        )
