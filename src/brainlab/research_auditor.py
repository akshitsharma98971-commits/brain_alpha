"""Quantitative research auditor: factor-family checks, sign-flip audits, DSR, and reports."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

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
