"""Quantitative research auditor: factor-family checks, sign-flip audits, DSR, and reports."""

from __future__ import annotations

import json
import math
import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .validation import canonicalize_expression

# Maps field/expression tokens to underlying Factor Zoo families so distinct
# datasets are never mistaken for distinct economic information.
_FACTOR_FAMILY_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "REVERSAL",
        (
            "atop4000",
            "specific_return",
            "resret",
            "strevrsl",
            "ltrevrsl",
            "ts_delta(close",
            "close/vwap",
            "returns",
        ),
    ),
    (
        "MOMENTUM",
        (
            "price_mo",
            "val_mo",
            "momentum",
            "indmom",
            "pct_chg_recent",
        ),
    ),
    (
        "VALUE",
        (
            "epp_",
            "ev_to_ebitda",
            "val_mo",
            "book_value",
            "fnd5_",
            "fnd27_",
            "earnings_yield",
        ),
    ),
    (
        "QUALITY",
        (
            "roe",
            "roa",
            "nptotor",
            "gross_inc",
            "ebitda",
            "operating_margin",
            "oper_mgn",
            "operatingrevenuegrowrate",
            "opercash",
            "nocfto",
            "free_cash_flow",
            "cashflow_op",
            "composite_fundamental_score",
            "dividend_quality",
            "accruals",
            "accounting_forensics",
            "anet_cash_flows",
            "global_fundamental_factor",
        ),
    ),
    (
        "LEVERAGE_CREDIT",
        (
            "debt",
            "leverage",
            "default_risk",
            "credit_risk",
            "creditworthiness",
            "credit_quality",
            "equitytoasset",
            "star_sr_",
        ),
    ),
    (
        "ANALYST_REVISION",
        (
            "analyst_",
            "anl10_",
            "anl69_",
            "estimate_revision",
            "bimonthly_consensus",
            "bimonthly_rating",
            "arm_revenue",
            "earnings_financial_event",
            "smartest_",
        ),
    ),
    (
        "INSTITUTIONAL_FLOW",
        (
            "oth561_",
            "rebalancing",
            "buy_portfolio",
            "sell_portfolio",
            "fund_holdings",
            "institutions",
        ),
    ),
    (
        "ATTENTION_SEARCH",
        (
            "search_interest",
            "search_activity",
            "search_engagement",
            "popularity",
        ),
    ),
    (
        "EVENT_SENTIMENT",
        (
            "news",
            "nws",
            "mws46_",
            "snt23_",
            "sentiment",
            "market_impact_indicator",
            "bearish_topic",
            "buyback_mention",
        ),
    ),
    (
        "LIQUIDITY_MICROSTRUCTURE",
        (
            "slippage",
            "transaction_cost",
            "trade_cost",
            "spread",
            "adv20",
            "ask_price",
            "bid_ask",
            "limit",
            "maximum_daily_price",
        ),
    ),
    (
        "VOLATILITY_RISK",
        (
            "resvol",
            "srisk",
            "beta",
            "rsk70_",
            "rsk60_",
            "rsk59_",
            "shortinterest",
            "crowding",
            "borrow",
        ),
    ),
    (
        "STATISTICAL_GROUP",
        (
            "sta1_",
            "oth455_relation_n2v",
            "oth715_",
        ),
    ),
)

_OPERAND_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")


@dataclass(frozen=True)
class TrialRecord:
    """Minimal simulation trial projection needed for research auditing."""

    trial_id: int
    alpha_id: str | None
    expression: str
    neutralization: str | None
    settings_key: str
    sharpe: float | None
    fitness: float | None
    turnover: float | None
    returns: float | None
    margin: float | None
    production_correlation: float | None = None
    dataset_category: str | None = None


@dataclass(frozen=True)
class SignFlipPair:
    """Matched `(X, reverse(X))` simulation pair sharing identical settings."""

    neutralization: str | None
    pos_alpha_id: str | None
    neg_alpha_id: str | None
    pos_expr: str
    neg_expr: str
    pos_sharpe: float
    neg_sharpe: float
    pos_turnover: float
    neg_turnover: float
    pos_returns: float
    neg_returns: float
    pos_margin: float | None
    neg_margin: float | None
    gross_sharpe_est: float
    drag_sharpe_est: float
    drag_returns_est: float
    sum_sharpe: float
    turnover_gap: float
    asymmetric: bool


@dataclass(frozen=True)
class SignFlipAuditSummary:
    """Aggregate sign-flip symmetry and turnover-drag fit across matched pairs."""

    pair_count: int
    asymmetric_count: int
    mean_drag_sharpe: float | None
    cost_intercept: float | None
    cost_slope: float | None
    cost_r2: float | None
    slope_bps_per_day: float | None
    by_neutralization: dict[str, dict[str, float]] = field(default_factory=dict)
    pairs: list[SignFlipPair] = field(default_factory=list)


@dataclass(frozen=True)
class BatchAuditReport:
    """Structured 10-section quantitative research audit report."""

    title: str
    research_hypothesis: str
    economic_mechanism: str
    underlying_factor_family: str
    potential_redundancy: str
    statistical_evidence: str
    confounding_variables: str
    data_limitations: str
    robustness_findings: str
    alternative_explanations: str
    final_assessment: str


def classify_factor_families(
    expression: str,
    fields: Iterable[str] | None = None,
) -> list[str]:
    """Classify an expression and its fields into underlying Factor Zoo families."""
    haystack = " ".join([expression.lower(), *(f.lower() for f in (fields or ()))])
    found: list[str] = []
    for family, tokens in _FACTOR_FAMILY_PATTERNS:
        if any(tok in haystack for tok in tokens):
            found.append(family)
    if not found:
        tokens = set(_OPERAND_RE.findall(haystack))
        if tokens & {"close", "open", "high", "low", "vwap", "volume"}:
            return ["REVERSAL"]
        return ["UNCLASSIFIED"]
    return found


def detect_dataset_vs_factor_redundancy(
    items: Sequence[tuple[str, str, Sequence[str] | None]],
) -> dict[str, Any]:
    """Flag when multiple `dataset_category` labels collapse onto overlapping factor families."""
    categories_by_family: dict[str, set[str]] = {}
    families_by_category: dict[str, set[str]] = {}
    for category, expression, fields in items:
        fams = classify_factor_families(expression, fields)
        cat_label = category or "Unknown"
        families_by_category.setdefault(cat_label, set()).update(fams)
        for fam in fams:
            categories_by_family.setdefault(fam, set()).add(cat_label)
    overlapping = {
        fam: sorted(cats)
        for fam, cats in categories_by_family.items()
        if len(cats) >= 2 and fam != "STATISTICAL_GROUP"
    }
    return {
        "total_items": len(items),
        "distinct_categories": len(families_by_category),
        "distinct_families": len(categories_by_family),
        "overlapping_families": overlapping,
        "dataset_diversity_exceeds_factor_diversity": bool(overlapping),
    }


def _strip_outer_reverse(expr: str) -> str | None:
    """Return inner expression if `expr` is strictly wrapped by an outer `reverse(...)`."""
    text = expr.strip()
    if not text.startswith("reverse(") or not text.endswith(")"):
        return None
    depth = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[len("reverse(") : idx].strip() if idx == len(text) - 1 else None
    return None


def _normalize_vector_neut_reverse(expr: str) -> str | None:
    """Normalize `vector_neut(reverse(A), B)` -> `vector_neut(A, B)` (linearly odd in A)."""
    text = expr.strip()
    if not text.startswith("vector_neut(reverse("):
        return None
    prefix_len = len("vector_neut(")
    depth = 0
    split_idx: int | None = None
    for idx in range(prefix_len, len(text)):
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                split_idx = idx
                break
    if split_idx is None:
        return None
    first_arg = text[prefix_len : split_idx + 1]
    inner = _strip_outer_reverse(first_arg)
    if inner is None:
        return None
    rest = text[split_idx + 1 :]
    return f"vector_neut({inner}{rest}"


def _linear_fit(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float, float] | None:
    """Compute OLS `(intercept, slope, r2)` if at least 2 points with non-zero variance."""
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 1e-12:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / denom
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys, strict=True))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return intercept, slope, r2


def audit_sign_flip_pairs(
    trials: Sequence[TrialRecord],
    *,
    asymmetry_threshold: float = 0.50,
    trading_days_per_year: int = 252,
) -> SignFlipAuditSummary:
    """Match exact `(X, reverse(X))` pairs sharing identical settings and quantify cost drag."""
    by_key: dict[tuple[str, str], TrialRecord] = {}
    for tr in trials:
        if None in (tr.sharpe, tr.turnover, tr.returns):
            continue
        by_key[(tr.expression.strip(), tr.settings_key)] = tr

    pairs: list[SignFlipPair] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    for neg in trials:
        if None in (neg.sharpe, neg.turnover, neg.returns):
            continue
        candidate_pos_expr = _strip_outer_reverse(neg.expression)
        if candidate_pos_expr is None:
            candidate_pos_expr = _normalize_vector_neut_reverse(neg.expression)
        if candidate_pos_expr is None:
            continue
        pos = by_key.get((candidate_pos_expr, neg.settings_key))
        if pos is None:
            continue
        dedupe_key = (pos.expression.strip(), neg.expression.strip(), neg.settings_key)
        if dedupe_key in seen_pairs:
            continue
        seen_pairs.add(dedupe_key)

        assert pos.sharpe is not None and neg.sharpe is not None
        assert pos.turnover is not None and neg.turnover is not None
        assert pos.returns is not None and neg.returns is not None
        sum_sh = pos.sharpe + neg.sharpe
        pairs.append(
            SignFlipPair(
                neutralization=pos.neutralization,
                pos_alpha_id=pos.alpha_id,
                neg_alpha_id=neg.alpha_id,
                pos_expr=pos.expression,
                neg_expr=neg.expression,
                pos_sharpe=pos.sharpe,
                neg_sharpe=neg.sharpe,
                pos_turnover=pos.turnover,
                neg_turnover=neg.turnover,
                pos_returns=pos.returns,
                neg_returns=neg.returns,
                pos_margin=pos.margin,
                neg_margin=neg.margin,
                gross_sharpe_est=(pos.sharpe - neg.sharpe) / 2.0,
                drag_sharpe_est=-(pos.sharpe + neg.sharpe) / 2.0,
                drag_returns_est=-(pos.returns + neg.returns) / 2.0,
                sum_sharpe=sum_sh,
                turnover_gap=abs(pos.turnover - neg.turnover),
                asymmetric=abs(sum_sh) >= asymmetry_threshold,
            )
        )

    if not pairs:
        return SignFlipAuditSummary(
            pair_count=0,
            asymmetric_count=0,
            mean_drag_sharpe=None,
            cost_intercept=None,
            cost_slope=None,
            cost_r2=None,
            slope_bps_per_day=None,
        )

    tos = [(p.pos_turnover + p.neg_turnover) / 2.0 for p in pairs]
    drags = [p.drag_returns_est for p in pairs]
    fit = _linear_fit(tos, drags)
    by_neut: dict[str, dict[str, float]] = {}
    for neut_key in sorted({p.neutralization or "UNKNOWN" for p in pairs}):
        sub = [p for p in pairs if (p.neutralization or "UNKNOWN") == neut_key]
        sub_to = [(p.pos_turnover + p.neg_turnover) / 2.0 for p in sub]
        sub_drag = [p.drag_returns_est for p in sub]
        sub_fit = _linear_fit(sub_to, sub_drag)
        entry: dict[str, float] = {
            "count": float(len(sub)),
            "mean_drag_sharpe": sum(p.drag_sharpe_est for p in sub) / len(sub),
            "mean_drag_returns": sum(sub_drag) / len(sub),
            "mean_turnover": sum(sub_to) / len(sub),
        }
        if sub_fit is not None:
            entry["cost_intercept"] = sub_fit[0]
            entry["cost_slope"] = sub_fit[1]
            entry["cost_r2"] = sub_fit[2]
        by_neut[neut_key] = entry

    return SignFlipAuditSummary(
        pair_count=len(pairs),
        asymmetric_count=sum(1 for p in pairs if p.asymmetric),
        mean_drag_sharpe=sum(p.drag_sharpe_est for p in pairs) / len(pairs),
        cost_intercept=fit[0] if fit else None,
        cost_slope=fit[1] if fit else None,
        cost_r2=fit[2] if fit else None,
        slope_bps_per_day=(fit[1] / trading_days_per_year * 10000.0) if fit else None,
        by_neutralization=by_neut,
        pairs=pairs,
    )


def deflated_sharpe_ratio_estimate(
    observed_sharpe: float,
    *,
    n_trials: int,
    n_obs: int = 1260,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Approximate Bailey & López de Prado (2014) Deflated Sharpe Ratio (0..1)."""
    if n_obs <= 2:
        return 0.0
    m = max(int(n_trials), 1)
    if m == 1:
        sr_star = 0.0
    else:
        euler_gamma = 0.5772156649015329
        z1 = _inv_norm_cdf(1.0 - 1.0 / m)
        z2 = _inv_norm_cdf(1.0 - 1.0 / (m * math.e))
        # Expected maximum annualized Sharpe under null (annualization sqrt(252))
        var_sr_trial = 252.0 / float(n_obs)
        sr_star = math.sqrt(var_sr_trial) * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    # Convert annualized Sharpe back to per-period Sharpe for variance formula
    sr_hat_p = observed_sharpe / math.sqrt(252.0)
    sr_star_p = sr_star / math.sqrt(252.0)
    denom_sq = max(
        1.0 - skewness * sr_hat_p + ((kurtosis - 1.0) / 4.0) * (sr_hat_p**2),
        1e-9,
    )
    z = (sr_hat_p - sr_star_p) * math.sqrt(n_obs - 1) / math.sqrt(denom_sq)
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _inv_norm_cdf(p: float) -> float:
    """Acklam-style rational approximation to the standard normal quantile function."""
    p_clamped = min(max(p, 1e-12), 1.0 - 1e-12)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p_clamped < plow:
        q = math.sqrt(-2.0 * math.log(p_clamped))
        num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        return num / den
    if p_clamped > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p_clamped))
        num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        return -num / den
    q = p_clamped - 0.5
    r = q * q
    num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
    den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
    return num / den


def canonical_settings_key(settings_json: str | None) -> tuple[str | None, str]:
    """Build a canonical hashable key from `settings_json` for controlled comparisons."""
    if not settings_json:
        return None, "{}"
    try:
        parsed = json.loads(settings_json)
    except json.JSONDecodeError:
        return None, settings_json
    if not isinstance(parsed, dict):
        return None, str(parsed)
    return parsed.get("neutralization"), json.dumps(parsed, sort_keys=True)


def render_batch_audit_markdown(report: BatchAuditReport) -> str:
    """Render a `BatchAuditReport` using the required 10-section auditor template."""
    return "\n".join(
        [
            f"# {report.title}",
            "",
            f"- **Research hypothesis:** {report.research_hypothesis}",
            f"- **Economic mechanism:** {report.economic_mechanism}",
            f"- **Underlying factor family:** {report.underlying_factor_family}",
            f"- **Potential redundancy:** {report.potential_redundancy}",
            f"- **Statistical evidence:** {report.statistical_evidence}",
            f"- **Confounding variables:** {report.confounding_variables}",
            f"- **Data limitations:** {report.data_limitations}",
            f"- **Robustness findings:** {report.robustness_findings}",
            f"- **Alternative explanations:** {report.alternative_explanations}",
            f"- **Final research assessment:** {report.final_assessment}",
            "",
        ]
    )


# ---------------------------------------------------------------------------
# Phase 5: 4-Level Research Similarity & Scientific Experiment Lineage
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimilarityAssessment:
    """Four-level research originality and duplication assessment."""

    is_duplicate: bool
    similarity_level: str  # EXACT, STRUCTURAL, ECONOMIC_FAMILY, EMPIRICAL, NOVEL
    exact_match: bool
    structural_match: bool
    cosmetic_variation: bool
    economic_similarity: float
    empirical_similarity: float | None
    matched_family: str
    is_justified_replication: bool
    evidence: list[str]


def _parameter_skeleton(expression: str) -> str:
    """Normalize numeric literals to `<N>` to detect cosmetic parameter sweeps."""
    canon = canonicalize_expression(expression, sign_invariant=True)
    return re.sub(r"\b\d+(?:\.\d+)?\b", "<N>", canon)


def _token_jaccard(a: str, b: str) -> float:
    ta = {t for t in re.findall(r"[a-z0-9_]+", a.lower()) if len(t) > 2}
    tb = {t for t in re.findall(r"[a-z0-9_]+", b.lower()) if len(t) > 2}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def assess_research_similarity(
    candidate_expr: str,
    candidate_hypothesis: str,
    prior_experiments: Sequence[dict[str, Any]],
    *,
    candidate_fields: Sequence[str] | None = None,
    candidate_returns: Sequence[float] | None = None,
    is_justified_replication: bool = False,
) -> SimilarityAssessment:
    """Measure research similarity across exact, structural, economic, and empirical levels."""
    cand_norm = re.sub(r"\s+", " ", candidate_expr.strip())
    cand_canon = canonicalize_expression(candidate_expr, sign_invariant=True)
    cand_skel = _parameter_skeleton(candidate_expr)
    cand_fams = set(classify_factor_families(candidate_expr, candidate_fields))

    exact_match = False
    structural_match = False
    cosmetic_var = False
    max_econ_sim = 0.0
    max_emp_sim: float | None = None
    matched_fam = ",".join(sorted(cand_fams))
    evidence: list[str] = []

    for prior in prior_experiments:
        p_expr = str(prior.get("expression") or "")
        p_hyp = str(prior.get("hypothesis") or "")
        p_fields = prior.get("fields") or []
        p_norm = re.sub(r"\s+", " ", p_expr.strip())
        if cand_norm and cand_norm == p_norm:
            exact_match = True
            evidence.append(f"Level 1 EXACT expression match with {prior.get('trial_id', '?')}")
        if p_expr:
            p_canon = canonicalize_expression(p_expr, sign_invariant=True)
            if cand_canon == p_canon:
                structural_match = True
                evidence.append(
                    f"Level 2 CANONICAL AST match with {prior.get('trial_id', '?')}"
                )
            elif cand_skel == _parameter_skeleton(p_expr):
                cosmetic_var = True
                evidence.append(
                    f"Level 2 COSMETIC parameter variation of {prior.get('trial_id', '?')}"
                )
        p_fams = set(classify_factor_families(p_expr, p_fields))
        fam_overlap = len(cand_fams & p_fams) / max(len(cand_fams | p_fams), 1)
        hyp_overlap = _token_jaccard(candidate_hypothesis, p_hyp)
        econ_sim = round(0.6 * fam_overlap + 0.4 * hyp_overlap, 4)
        if econ_sim > max_econ_sim:
            max_econ_sim = econ_sim
            if econ_sim >= 0.65:
                evidence.append(
                    f"Level 3 ECONOMIC similarity={econ_sim:.2f} (families={sorted(p_fams)})"
                )
        p_rets = prior.get("daily_returns")
        if candidate_returns and p_rets and len(candidate_returns) == len(p_rets):
            corr_res = pearson_correlation_stats(candidate_returns, p_rets)
            if corr_res.value is not None:
                if max_emp_sim is None or abs(corr_res.value) > abs(max_emp_sim):
                    max_emp_sim = corr_res.value
                if abs(corr_res.value) >= 0.70:
                    evidence.append(
                        f"Level 4 EMPIRICAL return correlation={corr_res.value:.3f}"
                    )

    if exact_match:
        level = "EXACT"
    elif structural_match or cosmetic_var:
        level = "STRUCTURAL"
    elif max_emp_sim is not None and abs(max_emp_sim) >= 0.70:
        level = "EMPIRICAL"
    elif max_econ_sim >= 0.75:
        level = "ECONOMIC_FAMILY"
    else:
        level = "NOVEL"

    is_dup = (
        exact_match
        or structural_match
        or cosmetic_var
        or (max_emp_sim is not None and abs(max_emp_sim) >= 0.80)
    ) and not is_justified_replication

    return SimilarityAssessment(
        is_duplicate=is_dup,
        similarity_level=level,
        exact_match=exact_match,
        structural_match=structural_match,
        cosmetic_variation=cosmetic_var,
        economic_similarity=max_econ_sim,
        empirical_similarity=max_emp_sim,
        matched_family=matched_fam,
        is_justified_replication=is_justified_replication,
        evidence=evidence,
    )


# ---------------------------------------------------------------------------
# Phase 6: Statistically Rigorous Evaluation (Zero Fabrication)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StatisticalResult:
    """Self-documenting statistical measurement with sample size, CI, and assumptions."""

    metric_name: str
    value: float | None
    status: str  # COMPUTED or INSUFFICIENT_DATA
    formula: str
    required_data: str
    assumptions: str
    sample_size: int
    missing_observations: int = 0
    confidence_interval: tuple[float, float] | None = None
    p_value: float | None = None
    is_heuristic: bool = False
    limitations: str = ""
    interpretation: str = ""


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _filter_paired(
    x: Sequence[float | None], y: Sequence[float | None]
) -> tuple[list[float], list[float], int]:
    xs: list[float] = []
    ys: list[float] = []
    missing = 0
    for a, b in zip(x, y, strict=False):
        if a is None or b is None or math.isnan(a) or math.isnan(b):
            missing += 1
        else:
            xs.append(float(a))
            ys.append(float(b))
    missing += abs(len(x) - len(y))
    return xs, ys, missing


def pearson_correlation_stats(
    x: Sequence[float | None],
    y: Sequence[float | None],
    *,
    z_crit: float = 1.96,
) -> StatisticalResult:
    """Compute Pearson r with Fisher z confidence interval and two-sided p-value."""
    xs, ys, missing = _filter_paired(x, y)
    n = len(xs)
    if n < 5:
        return StatisticalResult(
            metric_name="pearson_correlation",
            value=None,
            status="INSUFFICIENT_DATA",
            formula="r = cov(X,Y)/(std(X)*std(Y))",
            required_data="Paired finite numeric series with n >= 5",
            assumptions="Linearity, finite second moments",
            sample_size=n,
            missing_observations=missing,
            limitations="Fewer than 5 valid paired observations.",
            interpretation="INSUFFICIENT_DATA",
        )
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True))
    dx = sum((a - mx) ** 2 for a in xs)
    dy = sum((b - my) ** 2 for b in ys)
    denom = math.sqrt(dx * dy)
    if denom <= 1e-12:
        return StatisticalResult(
            metric_name="pearson_correlation",
            value=None,
            status="INSUFFICIENT_DATA",
            formula="r = cov(X,Y)/(std(X)*std(Y))",
            required_data="Non-zero variance in both series",
            assumptions="Non-degenerate series",
            sample_size=n,
            missing_observations=missing,
            limitations="Zero variance in at least one input series.",
            interpretation="INSUFFICIENT_DATA",
        )
    r = max(-1.0, min(1.0, num / denom))
    r_clamped = max(-0.999999, min(0.999999, r))
    fz = 0.5 * math.log((1.0 + r_clamped) / (1.0 - r_clamped))
    se = 1.0 / math.sqrt(max(n - 3, 1))
    ci_lo = math.tanh(fz - z_crit * se)
    ci_hi = math.tanh(fz + z_crit * se)
    z_stat = fz / se
    p_val = 2.0 * (1.0 - _norm_cdf(abs(z_stat)))
    return StatisticalResult(
        metric_name="pearson_correlation",
        value=round(r, 6),
        status="COMPUTED",
        formula="r = sum((x-mx)*(y-my))/sqrt(sum((x-mx)^2)*sum((y-my)^2))",
        required_data="Paired numeric series (n >= 5)",
        assumptions="Approximate bivariate normality for Fisher z CI",
        sample_size=n,
        missing_observations=missing,
        confidence_interval=(round(ci_lo, 6), round(ci_hi, 6)),
        p_value=round(p_val, 6),
        limitations="Sensitive to outliers and non-stationarity.",
        interpretation=f"r={r:.3f} (95% CI [{ci_lo:.3f}, {ci_hi:.3f}], p={p_val:.4f})",
    )


def _average_ranks(vals: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j - 1) / 2.0 + 1.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def spearman_correlation_stats(
    x: Sequence[float | None],
    y: Sequence[float | None],
) -> StatisticalResult:
    """Compute tie-adjusted Spearman rank correlation."""
    xs, ys, missing = _filter_paired(x, y)
    n = len(xs)
    if n < 5:
        return StatisticalResult(
            metric_name="spearman_correlation",
            value=None,
            status="INSUFFICIENT_DATA",
            formula="rho = pearson(rank(X), rank(Y))",
            required_data="Paired numeric series with n >= 5",
            assumptions="Monotonic relationship",
            sample_size=n,
            missing_observations=missing,
            interpretation="INSUFFICIENT_DATA",
        )
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    base = pearson_correlation_stats(rx, ry)
    return StatisticalResult(
        metric_name="spearman_correlation",
        value=base.value,
        status=base.status,
        formula="rho = pearson(average_rank(X), average_rank(Y))",
        required_data="Paired numeric series (n >= 5)",
        assumptions="Monotonic dependence; tie-adjusted ranks",
        sample_size=n,
        missing_observations=missing,
        confidence_interval=base.confidence_interval,
        p_value=base.p_value,
        limitations="Fisher z CI is approximate for rank correlations.",
        interpretation=f"rho={base.value}" if base.value is not None else "INSUFFICIENT_DATA",
    )


def lag_autocorrelation_stats(
    series: Sequence[float | None], *, lag: int = 1
) -> StatisticalResult:
    """Compute sample lag-k autocorrelation with Bartlett 95% CI."""
    clean = [float(v) for v in series if v is not None and not math.isnan(v)]
    missing = len(series) - len(clean)
    n = len(clean)
    if lag < 1 or n < lag + 5:
        return StatisticalResult(
            metric_name=f"autocorrelation_lag_{lag}",
            value=None,
            status="INSUFFICIENT_DATA",
            formula="acf(k) = sum((x_t - mu)(x_{t-k} - mu)) / sum((x_t - mu)^2)",
            required_data=f"Series length >= {lag + 5}",
            assumptions="Weak stationarity",
            sample_size=n,
            missing_observations=missing,
            interpretation="INSUFFICIENT_DATA",
        )
    mu = sum(clean) / n
    denom = sum((v - mu) ** 2 for v in clean)
    if denom <= 1e-12:
        return StatisticalResult(
            metric_name=f"autocorrelation_lag_{lag}",
            value=None,
            status="INSUFFICIENT_DATA",
            formula="acf(k)",
            required_data="Non-constant series",
            assumptions="Weak stationarity",
            sample_size=n,
            missing_observations=missing,
            interpretation="INSUFFICIENT_DATA",
        )
    num = sum((clean[t] - mu) * (clean[t - lag] - mu) for t in range(lag, n))
    acf = num / denom
    se = 1.0 / math.sqrt(n)
    ci = (round(acf - 1.96 * se, 6), round(acf + 1.96 * se, 6))
    p_val = 2.0 * (1.0 - _norm_cdf(abs(acf / se)))
    return StatisticalResult(
        metric_name=f"autocorrelation_lag_{lag}",
        value=round(acf, 6),
        status="COMPUTED",
        formula="acf(k) = sum((x_t - mu)(x_{t-k} - mu)) / sum((x_t - mu)^2)",
        required_data=f"Series length >= {lag + 5}",
        assumptions="Weak stationarity; white-noise Bartlett SE=1/sqrt(N)",
        sample_size=n,
        missing_observations=missing,
        confidence_interval=ci,
        p_value=round(p_val, 6),
        interpretation=f"acf({lag})={acf:.3f} (p={p_val:.4f})",
    )


def information_coefficient_stats(
    signals: Sequence[float | None],
    forward_returns: Sequence[float | None],
) -> StatisticalResult:
    """Cross-sectional Information Coefficient (Spearman rank IC)."""
    res = spearman_correlation_stats(signals, forward_returns)
    return StatisticalResult(
        metric_name="information_coefficient",
        value=res.value,
        status=res.status,
        formula="IC = Spearman(signal_t, forward_return_{t+1})",
        required_data="Aligned cross-sectional signals and forward returns (n >= 5)",
        assumptions="No look-ahead in signal_t relative to forward_return_{t+1}",
        sample_size=res.sample_size,
        missing_observations=res.missing_observations,
        confidence_interval=res.confidence_interval,
        p_value=res.p_value,
        limitations="Single cross-section IC; time-series mean IC requires multi-date panel.",
        interpretation=f"IC={res.value}" if res.value is not None else "INSUFFICIENT_DATA",
    )


def block_bootstrap_sharpe(
    daily_returns: Sequence[float | None],
    *,
    block_size: int = 21,
    n_boot: int = 400,
    seed: int = 42,
) -> StatisticalResult:
    """Moving-block bootstrap CI for annualized Sharpe ratio on real daily returns."""
    clean = [float(r) for r in daily_returns if r is not None and not math.isnan(r)]
    missing = len(daily_returns) - len(clean)
    n = len(clean)
    if n < 60 or block_size < 1:
        return StatisticalResult(
            metric_name="block_bootstrap_sharpe",
            value=None,
            status="INSUFFICIENT_DATA",
            formula="SR_ann = sqrt(252) * mean(r) / std(r)",
            required_data="Daily return series with n >= 60",
            assumptions="Stationary block dependence",
            sample_size=n,
            missing_observations=missing,
            limitations="Fewer than 60 daily return observations.",
            interpretation="INSUFFICIENT_DATA",
        )
    mu = sum(clean) / n
    var = sum((r - mu) ** 2 for r in clean) / max(n - 1, 1)
    if var <= 1e-18:
        return StatisticalResult(
            metric_name="block_bootstrap_sharpe",
            value=None,
            status="INSUFFICIENT_DATA",
            formula="SR_ann = sqrt(252) * mean(r) / std(r)",
            required_data="Non-zero return variance",
            assumptions="Non-degenerate return series",
            sample_size=n,
            missing_observations=missing,
            interpretation="INSUFFICIENT_DATA",
        )
    obs_sr = math.sqrt(252.0) * mu / math.sqrt(var)
    rng = random.Random(seed)
    b = min(block_size, n)
    n_blocks = max(1, math.ceil(n / b))
    max_start = n - b
    boot_srs: list[float] = []
    for _ in range(n_boot):
        sample: list[float] = []
        for _ in range(n_blocks):
            st = rng.randint(0, max_start)
            sample.extend(clean[st : st + b])
        sample = sample[:n]
        b_mu = sum(sample) / n
        b_var = sum((r - b_mu) ** 2 for r in sample) / max(n - 1, 1)
        if b_var > 1e-18:
            boot_srs.append(math.sqrt(252.0) * b_mu / math.sqrt(b_var))
    if len(boot_srs) < 20:
        return StatisticalResult(
            metric_name="block_bootstrap_sharpe",
            value=round(obs_sr, 4),
            status="INSUFFICIENT_DATA",
            formula="SR_ann",
            required_data="Non-degenerate bootstrap resamples",
            assumptions="Stationarity",
            sample_size=n,
            missing_observations=missing,
            interpretation="INSUFFICIENT_DATA",
        )
    boot_srs.sort()
    lo = boot_srs[int(0.025 * len(boot_srs))]
    hi = boot_srs[int(0.975 * len(boot_srs))]
    return StatisticalResult(
        metric_name="block_bootstrap_sharpe",
        value=round(obs_sr, 4),
        status="COMPUTED",
        formula="Moving-block bootstrap (block=21d) of sqrt(252)*mean(r)/std(r)",
        required_data="Daily return series (n >= 60)",
        assumptions=f"Weak stationarity within {b}-day blocks",
        sample_size=n,
        missing_observations=missing,
        confidence_interval=(round(lo, 4), round(hi, 4)),
        limitations="Assumes return distribution is stationary over sample.",
        interpretation=f"SR={obs_sr:.2f} (95% block-bootstrap CI [{lo:.2f}, {hi:.2f}])",
    )


def benjamini_hochberg_fdr(
    p_values: Sequence[float], *, alpha: float = 0.05
) -> dict[str, Any]:
    """Benjamini-Hochberg False Discovery Rate (FDR) adjustment for multiple testing."""
    m = len(p_values)
    if m == 0:
        return {"status": "INSUFFICIENT_DATA", "rejected_indices": [], "adjusted_p_values": []}
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adj = [1.0] * m
    prev = 1.0
    for rank_rev in range(m, 0, -1):
        orig_idx, p = indexed[rank_rev - 1]
        val = min(prev, p * m / rank_rev, 1.0)
        adj[orig_idx] = round(val, 6)
        prev = val
    rejected = [i for i, ap in enumerate(adj) if ap <= alpha]
    return {
        "status": "COMPUTED",
        "alpha": alpha,
        "num_tests": m,
        "rejected_indices": rejected,
        "adjusted_p_values": adj,
    }


def rigorous_deflated_sharpe_ratio(
    daily_returns: Sequence[float | None],
    *,
    n_trials: int,
) -> StatisticalResult:
    """Compute Bailey & López de Prado (2014) DSR from actual daily returns & moments."""
    clean = [float(r) for r in daily_returns if r is not None and not math.isnan(r)]
    missing = len(daily_returns) - len(clean)
    n = len(clean)
    if n < 60:
        return StatisticalResult(
            metric_name="deflated_sharpe_ratio",
            value=None,
            status="INSUFFICIENT_DATA",
            formula="DSR = Phi((SR - SR*) * sqrt(T-1) / sqrt(1 - skew*SR + ((kurt-1)/4)*SR^2))",
            required_data="Daily return series with n >= 60",
            assumptions="Finite 4th moment",
            sample_size=n,
            missing_observations=missing,
            limitations="Daily return series unavailable or < 60 observations.",
            interpretation="INSUFFICIENT_DATA",
        )
    mu = sum(clean) / n
    m2 = sum((r - mu) ** 2 for r in clean) / n
    if m2 <= 1e-18:
        return StatisticalResult(
            metric_name="deflated_sharpe_ratio",
            value=None,
            status="INSUFFICIENT_DATA",
            formula="DSR",
            required_data="Non-zero return variance",
            assumptions="Finite 4th moment",
            sample_size=n,
            missing_observations=missing,
            interpretation="INSUFFICIENT_DATA",
        )
    sd = math.sqrt(m2)
    m3 = sum((r - mu) ** 3 for r in clean) / n
    m4 = sum((r - mu) ** 4 for r in clean) / n
    skew = m3 / (sd**3)
    kurt = m4 / (m2**2)
    ann_sr = math.sqrt(252.0) * mu / math.sqrt(m2 * n / (n - 1))
    dsr = deflated_sharpe_ratio_estimate(
        ann_sr,
        n_trials=max(n_trials, 1),
        n_obs=n,
        skewness=skew,
        kurtosis=kurt,
    )
    return StatisticalResult(
        metric_name="deflated_sharpe_ratio",
        value=round(dsr, 6),
        status="COMPUTED",
        formula="Bailey & López de Prado (2014) DSR with sample skewness & kurtosis",
        required_data="Daily return series (n >= 60) and family trial count M",
        assumptions="Independent trials under null; finite 4th moment",
        sample_size=n,
        missing_observations=missing,
        is_heuristic=False,
        limitations="Assumes M independent trials in family.",
        interpretation=f"DSR={dsr:.4f} (M={n_trials}, T={n}, skew={skew:.2f}, kurt={kurt:.2f})",
    )


def probability_of_backtest_overfitting(
    trial_subperiod_sharpes: Sequence[Sequence[float]],
) -> StatisticalResult:
    """Estimate Probability of Backtest Overfitting (PBO) across S subperiods & M trials."""
    m = len(trial_subperiod_sharpes)
    if m < 2 or not all(len(row) >= 4 for row in trial_subperiod_sharpes):
        return StatisticalResult(
            metric_name="probability_of_backtest_overfitting",
            value=None,
            status="INSUFFICIENT_DATA",
            formula="PBO = P(OOS_rank(IS_best) < 0.5)",
            required_data="At least 2 trials each evaluated over >= 4 chronological subperiods",
            assumptions="Symmetric IS/OOS subperiod splits (CSCV)",
            sample_size=m,
            limitations="Insufficient trials or subperiods for CSCV PBO.",
            interpretation="INSUFFICIENT_DATA",
        )
    s_count = min(len(row) for row in trial_subperiod_sharpes)
    half = s_count // 2
    from itertools import combinations

    combos = list(combinations(range(s_count), half))
    if len(combos) > 128:
        combos = combos[:128]
    overfit_count = 0
    for is_idx in combos:
        is_set = set(is_idx)
        oos_idx = [j for j in range(s_count) if j not in is_set]
        is_means = [
            sum(trial_subperiod_sharpes[t][j] for j in is_idx) / len(is_idx) for t in range(m)
        ]
        oos_means = [
            sum(trial_subperiod_sharpes[t][j] for j in oos_idx) / len(oos_idx) for t in range(m)
        ]
        best_t = max(range(m), key=lambda t: is_means[t])
        best_oos = oos_means[best_t]
        rank_below = sum(1 for v in oos_means if v <= best_oos) / m
        if rank_below < 0.5:
            overfit_count += 1
    pbo = overfit_count / len(combos)
    return StatisticalResult(
        metric_name="probability_of_backtest_overfitting",
        value=round(pbo, 6),
        status="COMPUTED",
        formula="CSCV PBO = fraction of IS/OOS splits where IS-optimal trial is below OOS median",
        required_data="M >= 2 trials x S >= 4 subperiod Sharpes",
        assumptions="Exchangeable chronological subperiods",
        sample_size=len(combos),
        limitations="Bounded to <= 128 CSCV splits for O(1) laptop runtime.",
        interpretation=f"PBO={pbo:.3f} across {len(combos)} CSCV splits ({m} trials)",
    )
