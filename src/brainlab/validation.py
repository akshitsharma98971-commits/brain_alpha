"""Static candidate checks and gate evaluation with stable reason codes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from brainlab.llm import AlphaIdea, SanitizedResearchContext

DEFAULT_THRESHOLDS = Path(__file__).resolve().parents[2] / "config" / "thresholds.yaml"


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    severity: str = "FAIL"


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    issues: list[ValidationIssue]
    operator_count: int
    field_count: int
    nesting_depth: int
    window_lengths: list[int]


@dataclass(frozen=True)
class GateResult:
    code: str
    passed: bool | None
    actual: float | str | None
    threshold: float | str | None
    message: str
    hard_gate: bool = True


def load_thresholds(path: Path = DEFAULT_THRESHOLDS) -> dict[str, Any]:
    try:
        result = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not load thresholds from {path}.") from exc
    if not isinstance(result, dict):
        raise ValueError("config/thresholds.yaml must contain a YAML mapping.")
    return result


def _nesting_depth(expression: str) -> int:
    depth = maximum = 0
    for character in expression:
        if character == "(":
            depth += 1
            maximum = max(maximum, depth)
        elif character == ")":
            depth -= 1
            if depth < 0:
                return maximum
    return maximum


def _call_names(expression: str) -> list[str]:
    return re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression)


def _time_series_windows(expression: str) -> list[int]:
    return [
        int(value)
        for value in re.findall(
            r"\bts_[A-Za-z0-9_]+\s*\([^)]*,\s*(\d+)\s*\)", expression, re.IGNORECASE
        )
    ]


def _field_ids_in_expression(expression: str, field_ids: set[str]) -> set[str]:
    return {
        field_id
        for field_id in field_ids
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(field_id)}(?![A-Za-z0-9_])", expression)
    }


def validate_idea(
    idea: AlphaIdea,
    context: SanitizedResearchContext,
    thresholds: dict[str, Any],
) -> ValidationResult:
    """Validate expression structure against only the supplied live catalogs."""
    issues: list[ValidationIssue] = []
    expression = idea.expression
    field_by_id = {field.field_id: field for field in context.catalog_fields}
    allowed_field_ids = set(field_by_id)
    allowed_operator_names = {operator.name for operator in context.operator_catalog}
    used_fields = _field_ids_in_expression(expression, allowed_field_ids)
    called_operators = _call_names(expression)
    operators_count = len(called_operators)
    nesting = _nesting_depth(expression)
    windows = _time_series_windows(expression)
    listed_fields = set(idea.fields)

    unknown_fields = listed_fields - allowed_field_ids
    if unknown_fields:
        issues.append(
            ValidationIssue("UNKNOWN_FIELD", "Candidate lists field IDs absent from the catalog.")
        )
    missing_expression_fields = listed_fields - used_fields
    if missing_expression_fields:
        issues.append(
            ValidationIssue(
                "FIELD_NOT_IN_EXPRESSION",
                "A listed candidate field does not appear in the expression.",
            )
        )
    unlisted_expression_fields = used_fields - listed_fields
    if unlisted_expression_fields:
        issues.append(
            ValidationIssue(
                "UNLISTED_FIELD",
                "The expression uses a catalog field absent from the candidate field list.",
            )
        )
    unknown_operators = set(called_operators) - allowed_operator_names
    if unknown_operators:
        issues.append(
            ValidationIssue(
                "UNKNOWN_OPERATOR", "Expression calls an operator absent from the catalog."
            )
        )
    reused = listed_fields & set(context.used_field_ids)
    if reused:
        issues.append(
            ValidationIssue(
                "DUPLICATE_FIELD_FAMILY", "Candidate reuses a field marked as already used."
            )
        )

    search_thresholds = thresholds["search"]
    global_gates = search_thresholds["global"]
    category = idea.category_target.lower()
    category_gates = search_thresholds.get(category, {})
    max_fields = int(category_gates.get("max_fields", global_gates["max_fields"]))
    if len(listed_fields) > max_fields:
        issues.append(
            ValidationIssue("FIELD_COUNT", f"Candidate exceeds the {max_fields}-field limit.")
        )
    operator_limit = min(
        int(category_gates.get("max_operators", global_gates["max_operators"])),
        int(global_gates["max_operators"]),
    )
    if operators_count > operator_limit:
        issues.append(
            ValidationIssue(
                "OPERATOR_COUNT", f"Expression exceeds the {operator_limit}-operator limit."
            )
        )
    if nesting > int(global_gates["max_nesting"]):
        issues.append(
            ValidationIssue("NESTING_DEPTH", "Expression exceeds the maximum nesting depth.")
        )

    coverage_min = float(thresholds["catalog"]["min_field_coverage"])
    for field_id in listed_fields & allowed_field_ids:
        coverage = field_by_id[field_id].coverage
        if coverage is None or float(coverage) < coverage_min:
            issues.append(
                ValidationIssue(
                    "LOW_FIELD_COVERAGE", f"Field {field_id} is below the catalog coverage gate."
                )
            )
    if category == "atom":
        subcategories = {
            field_by_id[field].subcategory for field in listed_fields if field in field_by_id
        }
        if len(subcategories) > 1 or (subcategories and "" in subcategories):
            issues.append(
                ValidationIssue(
                    "ATOM_SUBCATEGORY", "Atom fields must share one known dataset subcategory."
                )
            )

    if re.search(r"\b(?:19|20|21)\d{2}\b", expression):
        issues.append(
            ValidationIssue("HARDCODED_YEAR", "Expression contains a hard-coded calendar year.")
        )
    if any(window <= 2 for window in windows):
        issues.append(
            ValidationIssue("WINDOW_TOO_SHORT", "Time-series windows of 2 or less are forbidden.")
        )
    invalid_windows = [window for window in windows if window % 5 != 0 and window % 21 != 0]
    if invalid_windows:
        issues.append(
            ValidationIssue(
                "WINDOW_NOT_STANDARD", "Time-series windows must be multiples of 5 or 21."
            )
        )
    if re.search(r"/\s*(?!max\s*\(|abs\s*\()", expression):
        issues.append(
            ValidationIssue(
                "UNGUARDED_DENOMINATOR", "Division must guard its denominator with max() or abs()."
            )
        )

    return ValidationResult(
        passed=not issues,
        issues=issues,
        operator_count=operators_count,
        field_count=len(listed_fields),
        nesting_depth=nesting,
        window_lengths=windows,
    )


def evaluate_gates(
    metrics: dict[str, float | None],
    category: str,
    thresholds: dict[str, Any],
    *,
    platform_checks: dict[str, bool | None] | None = None,
) -> list[GateResult]:
    """Apply user-configured numeric gates without filling missing metrics by estimation."""
    category_key = category.lower()
    search_thresholds = thresholds["search"]
    category_gates = search_thresholds.get(category_key, {})
    global_gates = search_thresholds["global"]
    checks: list[GateResult] = []

    def compare(
        code: str,
        metric: str,
        threshold: float,
        relation: str,
        message: str,
        *,
        hard_gate: bool = True,
    ) -> None:
        actual = metrics.get(metric)
        if actual is None:
            checks.append(GateResult(code, None, None, threshold, f"{message}: N/A from API."))
            return
        if relation == "min":
            passed = actual >= threshold
        elif relation == "lt":
            passed = actual < threshold
        else:
            passed = actual <= threshold
        checks.append(GateResult(code, passed, actual, threshold, message, hard_gate))

    if category_key == "powerpool":
        compare("SHARPE", "sharpe", float(category_gates["sharpe_min"]), "min", "PowerPool Sharpe")
        compare(
            "SELF_CORRELATION",
            "self_correlation",
            float(category_gates["self_correlation_max"]),
            "lt",
            "PowerPool self-correlation",
        )
    else:
        compare("SHARPE", "sharpe", float(category_gates["sharpe_min"]), "min", "Sharpe")
        compare("FITNESS", "fitness", float(category_gates["fitness_min"]), "min", "Fitness")
        compare(
            "SELF_CORRELATION",
            "self_correlation",
            float(category_gates["self_correlation_max"]),
            "lt",
            "Self-correlation",
        )
        compare(
            "PRODUCTION_CORRELATION",
            "production_correlation",
            float(category_gates["production_correlation_max"]),
            "lt",
            "Production correlation",
        )
        compare(
            "PRODUCTION_PLATFORM_CAP",
            "production_correlation",
            float(category_gates["platform_production_correlation_cap"]),
            "lt",
            "Platform production-correlation cap",
        )

    compare(
        "TURNOVER_FLOOR", "turnover", float(global_gates["turnover_min"]), "min", "Turnover floor"
    )
    compare(
        "TURNOVER_TARGET",
        "turnover",
        float(global_gates["turnover_target_max"]),
        "lt",
        "Turnover target",
        hard_gate=False,
    )
    compare(
        "TURNOVER_CAP",
        "turnover",
        float(global_gates["turnover_hard_cap"]),
        "lt",
        "Turnover hard cap",
    )
    compare(
        "MARGIN", "margin", float(global_gates["margin_min_bps"]), "min", "Margin in basis points"
    )
    compare(
        "SINGLE_YEAR_PNL_SHARE",
        "max_single_year_pnl_share",
        float(global_gates["max_single_year_pnl_share"]),
        "max",
        "Maximum single-year PnL share",
    )
    for code, metric_name in (
        ("SUB_UNIVERSE_SHARPE", "sub_universe_sharpe_check"),
        ("IS_LADDER", "is_ladder_check"),
        ("CONCENTRATED_WEIGHT", "concentrated_weight_check"),
    ):
        if metric_name == "is_ladder_check" and category_key in {"atom", "powerpool"}:
            checks.append(
                GateResult(
                    code,
                    None,
                    "EXEMPT",
                    None,
                    f"{category_key.title()} is exempt from IS Ladder Sharpe.",
                )
            )
            continue
        passed = (platform_checks or {}).get(metric_name)
        checks.append(
            GateResult(
                code,
                passed,
                None,
                None,
                "Platform check" if passed is not None else "Platform check: N/A.",
            )
        )
    return checks
