"""Runtime Quant Principles Engine distilled from core academic & practitioner literature."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


@dataclass(frozen=True)
class StrategyBlueprint:
    category: str
    book_anchors: str
    economic_mechanisms: str
    fastexpr_patterns: tuple[str, ...]
    anti_patterns: str
    preferred_pair_tokens: tuple[tuple[str, str], ...] = ()


STRATEGY_BLUEPRINTS: dict[str, StrategyBlueprint] = {
    "Fundamental": StrategyBlueprint(
        category="Fundamental",
        book_anchors=(
            "Fama & French (1992, 2006, 2015 Five-Factor), Novy-Marx (2013 Gross Profitability), "
            "Asness, Frazzini & Pedersen (2019 QMJ), Penman, O'Glove, Schilit, "
            "Hou, Xue & Zhang (2020)"
        ),
        economic_mechanisms=(
            "Unlevered gross/operating profitability scaled by Assets/Sales (Novy-Marx 2013), "
            "conservative asset growth (Fama-French CMA), and cash-conversion quality vs accruals "
            "outperform without relying on crowded Market-Cap Value multiples (cap-scaled "
            "earnings yield alone causes ProdCorr > 0.80)."
        ),
        fastexpr_patterns=(
            "regression_neut(group_rank(ts_rank(divide(profit_metric, max(assets, 1.0)), 252), "
            "subindustry), rank(divide(earnings_metric, max(cap, 1.0))))",
            "group_rank(subtract(ts_rank(divide(cash_flow, max(assets, 1.0)), 252), "
            "ts_rank(ts_delta(assets, 252), 252)), subindustry)",
        ),
        anti_patterns=(
            "STRICT PRODCORR RULE: Never rely solely on cap-scaled Valuation/Earnings Yield "
            "(ProdCorr ~0.85). Scale operating quality by Assets/Sales, orthogonalize via "
            "regression_neut, and neutralize by subindustry."
        ),
        preferred_pair_tokens=(
            ("cash", "accrual"),
            ("cfo", "asset"),
            ("ebit", "asset"),
            ("gross", "asset"),
            ("margin", "debt"),
        ),
    ),
    "Earnings": StrategyBlueprint(
        category="Earnings",
        book_anchors=(
            "Tulchinsky (Finding Alphas), Jegadeesh & Titman (1993, 2001), "
            "Kahneman & Tversky, Ball & Brown PEAD, Schwert (2003)"
        ),
        economic_mechanisms=(
            "Post-earnings announcement drift (PEAD): investors underreact to margin- and "
            "cash-backed revenue surprises while over-extrapolating one-off GAAP beats over 21-63d."
        ),
        fastexpr_patterns=(
            "ts_mean(group_rank(surprise_metric, subindustry), 21)",
            "group_neutralize(subtract(rank(actual), rank(prior_or_expected)), subindustry)",
        ),
        anti_patterns=(
            "Avoid unsmoothed 1-day spikes or single-year PnL > 40%; check ProdCorr < 0.65."
        ),
        preferred_pair_tokens=(("surprise", "prior"), ("eps", "rev"), ("actual", "est")),
    ),
    "Analyst": StrategyBlueprint(
        category="Analyst",
        book_anchors=(
            "Grinold & Kahn (Active Portfolio Management), Kelly, Pruitt & Su (2019 IPCA), "
            "Asness, Moskowitz & Pedersen (2013 Value & Momentum Everywhere), "
            "Moskowitz & Grinblatt (1999 Industry Momentum)"
        ),
        economic_mechanisms=(
            "Cross-analyst dispersion, revision acceleration, and SmartEstimate surprises "
            "residualized against crowded momentum and earnings yield (Kelly-Pruitt-Su factor "
            "control) capture slow behavioral drift with ProdCorr < 0.65."
        ),
        fastexpr_patterns=(
            "regression_neut(group_rank(ts_rank(divide(smart_est, max(assets, 1.0)), 252), "
            "subindustry), rank(ts_mean(returns, 63)))",
            "ts_mean(group_neutralize(subtract(rank(up_rev), rank(dn_rev)), subindustry), 10)",
        ),
        anti_patterns=(
            "Raw SmartEstimate/cap yields hit ProdCorr ~0.85. Residualize against Valuation/Cap "
            "or pair orthogonal microstructure flow; use ts_mean/decay=4-5."
        ),
        preferred_pair_tokens=(
            ("up", "dn"),
            ("raising", "lowering"),
            ("smart", "consensus"),
            ("fy1", "fy2"),
        ),
    ),
    "Model": StrategyBlueprint(
        category="Model",
        book_anchors=(
            "Gu, Kelly & Xiu (2020, 2021 ML Asset Pricing), Kelly, Pruitt & Su (2019), "
            "Grinold & Kahn (IR=IC*sqrt(BR)), Bailey & López de Prado (2014 DSR/PBO)"
        ),
        economic_mechanisms=(
            "Nonlinear interaction & latent factor residualization: combining low-correlation "
            "margin/quality trajectories with execution-flow or liquidity conditioning captures "
            "cross-characteristic predictability while keeping ProdCorr < 0.65."
        ),
        fastexpr_patterns=(
            "regression_neut(group_rank(ts_rank(model_quality, 252), subindustry), "
            "rank(crowded_proxy))",
            "group_neutralize(subtract(rank(quality_model), rank(accrual_model)), subindustry)",
        ),
        anti_patterns=(
            "Never wrap single-field rank(zscore(x)); orthogonalize against size/beta/value "
            "and enforce Bailey-López de Prado DSR trial-count discipline."
        ),
        preferred_pair_tokens=(
            ("cashflow", "accrual"),
            ("quality", "risk"),
            ("positive", "negative"),
            ("predict", "prior"),
        ),
    ),
    "Option": StrategyBlueprint(
        category="Option",
        book_anchors=(
            "Sinclair (Volatility Trading), Natenberg, Gatheral, Hull, Taleb, "
            "Ang et al. (2006 Low-Volatility), Frazzini & Pedersen (2014 BAB)"
        ),
        economic_mechanisms=(
            "Implied-vs-realized volatility spread, put-call skew, and open-interest horizon slope "
            "conditioned on realized volatility/liquidity capture hedging premia."
        ),
        fastexpr_patterns=(
            "regression_neut(ts_mean(group_neutralize(subtract(rank(iv_call), rank(iv_put)), "
            "subindustry), 10), rank(volatility_proxy))",
            "ts_zscore(ts_mean(skew_or_oi_spread, 10), 63)",
        ),
        anti_patterns=(
            "Static 90d/180d call-put IV skew fails sub-universe Sharpe (<0.70) and hits "
            "ProdCorr ~0.90; condition on liquidity/volatility and enforce sub-universe >= 70%."
        ),
        preferred_pair_tokens=(
            ("put", "call"),
            ("30", "90"),
            ("20", "120"),
            ("implied", "realized"),
            ("skew", "vol"),
        ),
    ),
    "Short Interest": StrategyBlueprint(
        category="Short Interest",
        book_anchors=(
            "D'Avolio short-sale constraints, Asness et al. (2019), "
            "Amen & Denev (Alternative Data), Narang (Inside the Black Box)"
        ),
        economic_mechanisms=(
            "Borrow utilization and rising short interest surprise identify informed bearish "
            "conviction and short-squeeze fragility relative to subindustry peers."
        ),
        fastexpr_patterns=(
            "ts_mean(group_neutralize(ts_delta(rank(short_metric), 21), subindustry), 10)",
            "ts_mean(group_neutralize(subtract(rank(short_cur), rank(short_prior)), "
            "subindustry), 10)",
        ),
        anti_patterns=(
            "Short interest updates biweekly; smooth 10-21d and check turnover < 25%."
        ),
        preferred_pair_tokens=(("short", "prior"), ("utilization", "fee"), ("supply", "demand")),
    ),
    "News": StrategyBlueprint(
        category="News",
        book_anchors=(
            "Amen & Denev, De Bondt & Thaler (1985 Overreaction), "
            "Grinblatt & Han (2005 Behavioral Anchoring), Tetlock"
        ),
        economic_mechanisms=(
            "Media tone divergence vs price/attention response captures behavioral overreaction "
            "reversals or slow institutional underreaction drift."
        ),
        fastexpr_patterns=(
            "ts_mean(group_neutralize(subtract(rank(vec_avg(pos)), rank(vec_avg(neg))), "
            "industry), 10)",
            "ts_zscore(ts_mean(vec_avg(sentiment_field), 5), 63)",
        ),
        anti_patterns=(
            "News vectors MUST use vec_avg/vec_sum and ts_mean(10-21) + decay=5."
        ),
        preferred_pair_tokens=(("positive", "negative"), ("pos", "neg"), ("fast", "slow")),
    ),
    "Sentiment": StrategyBlueprint(
        category="Sentiment",
        book_anchors=(
            "De Bondt & Thaler (1985), Grinblatt & Han (2005), Kahneman & Tversky, Amen & Denev"
        ),
        economic_mechanisms=(
            "Crowd sentiment extremes and behavioral reference-price anchoring drive gradual "
            "mean reversion or diffusion drift."
        ),
        fastexpr_patterns=(
            "ts_mean(group_neutralize(subtract(rank(pos_bull), rank(neg_bear)), industry), 10)",
            "ts_zscore(ts_mean(sentiment_field, 5), 63)",
        ),
        anti_patterns="Always smooth daily sentiment with ts_mean(..., 10/21) and decay 3-5.",
        preferred_pair_tokens=(("positive", "negative"), ("bull", "bear"), ("up", "down")),
    ),
    "Institutions": StrategyBlueprint(
        category="Institutions",
        book_anchors=(
            "Sias (2007 Institutional Flow Persistence), Moskowitz & Grinblatt (1999), "
            "Chincarini & Kim (QEPM)"
        ),
        economic_mechanisms=(
            "Sias (2007) institutional herding and gradual ETF/fund accumulation flows predict "
            "persistent demand without overlapping standard price-momentum factors."
        ),
        fastexpr_patterns=(
            "ts_mean(group_neutralize(subtract(rank(inst_buy), rank(inst_sell)), "
            "subindustry), 21)",
            "group_neutralize(ts_delta(rank(inst_ownership), 63), subindustry)",
        ),
        anti_patterns="Ownership/ETF flows require 21-63d horizons and ProdCorr verification.",
        preferred_pair_tokens=(("buy", "sell"), ("positive", "negative"), ("inflow", "outflow")),
    ),
    "Insiders": StrategyBlueprint(
        category="Insiders",
        book_anchors="Lakonishok & Lee, Tortoriello, Finding Alphas",
        economic_mechanisms=(
            "Cluster insider buying signals management valuation conviction, whereas routine "
            "option-exercise selling is noisy."
        ),
        fastexpr_patterns=(
            "ts_mean(group_rank(insider_buy_metric, industry), 21)",
            "group_neutralize(subtract(rank(insider_buy), rank(insider_sell)), sector)",
        ),
        anti_patterns="Insider events are sparse; smooth 21-63d and guard single-year PnL <= 40%.",
        preferred_pair_tokens=(("buy", "sell"), ("purchase", "sale")),
    ),
    "Price Volume": StrategyBlueprint(
        category="Price Volume",
        book_anchors=(
            "Cont, Kukanov & Stoikov (2014 OFI Price Impact), Amihud (2002 Illiquidity), "
            "Chordia, Roll & Subrahmanyam (2008), Daniel & Moskowitz (2016 Momentum Crashes), "
            "Jegadeesh (1990), Moskowitz, Ooi & Pedersen (2012 TSMOM), "
            "Grinblatt & Han (2005 Disposition Effect)"
        ),
        economic_mechanisms=(
            "Cont-Kukanov-Stoikov (2014) order-flow imbalance (OFI) conditioned on Amihud "
            "illiquidity/depth, Grinblatt-Han (2005) volume-weighted capital gains overhang, "
            "and Daniel-Moskowitz (2016) volatility-scaled momentum/reversion generate "
            "low-ProdCorr (<0.65) alpha once smoothed 10-21d."
        ),
        fastexpr_patterns=(
            "ts_mean(regression_neut(group_neutralize(rank(ofi_or_corr_signal), subindustry), "
            "rank(ts_returns(close, 5))), 21)",
            "ts_mean(group_neutralize(multiply(rank(amihud_illiquidity), rank(ofi_signal)), "
            "subindustry), 15)",
        ),
        anti_patterns=(
            "STRICT: Raw PV reversal/momentum hits 100%+ turnover and >0.75 prod_corr. "
            "ALWAYS residualize against returns/volatility, smooth 10-21d with decay=5, and "
            "verify SubUniv >= 70% and ProdCorr < 0.65."
        ),
        preferred_pair_tokens=(("vwap", "close"), ("volume", "volatility"), ("bid", "ask")),
    ),
    "Risk": StrategyBlueprint(
        category="Risk",
        book_anchors=(
            "Frazzini & Pedersen (2014 BAB), Ang et al. (2006 Low-Volatility), "
            "Clarke, de Silva & Thorley (2013), Daniel & Moskowitz (2016), "
            "Asness et al. (2019 QMJ)"
        ),
        economic_mechanisms=(
            "Leverage-constrained betting against beta (BAB) and low idiosyncratic/downside "
            "volatility scaled by volatility regimes outperform high-beta lottery stocks."
        ),
        fastexpr_patterns=(
            "regression_neut(group_neutralize(subtract(rank(quality_or_upside), "
            "rank(beta_or_downside)), subindustry), rank(cap))",
            "ts_delta(group_rank(risk_factor, industry), 21)",
        ),
        anti_patterns=(
            "Raw risk-factor loadings hit ProdCorr > 0.85; pair with dynamic volatility ratios "
            "or orthogonalize via regression_neut."
        ),
        preferred_pair_tokens=(("upside", "downside"), ("idio", "beta"), ("vol", "skew")),
    ),
}

_DEFAULT_BLUEPRINT = StrategyBlueprint(
    category="General",
    book_anchors=(
        "Fama-French (2015), Novy-Marx (2013), Asness QMJ/BAB, Jegadeesh-Titman (1993), "
        "Daniel-Moskowitz (2016), Amihud (2002), Cont-Kukanov-Stoikov (2014 OFI), "
        "Gu-Kelly-Xiu (2020), Kelly-Pruitt-Su (2019), Bailey-López de Prado (2014 DSR/PBO)"
    ),
    economic_mechanisms=(
        "Orthogonal factor construction combining uncrowded order-flow imbalance (OFI), "
        "liquidity/volatility conditioning, disposition reference anchors, and asset-scaled "
        "operating quality with explicit residualization."
    ),
    fastexpr_patterns=(
        "regression_neut(group_rank(signal_a, subindustry), rank(crowded_factor))",
        "ts_mean(group_neutralize(subtract(rank(signal_a), rank(signal_b)), subindustry), 15)",
    ),
    anti_patterns=(
        "Never leave raw cap-scaled earnings yield un-orthogonalized (ProdCorr ~0.85); "
        "no rank(zscore(x)), no parameter sweeps."
    ),
)


def get_principles_prompt(dataset_category: str, theme: str = "") -> str:
    """Build a compact, literature-grounded research blueprint for alpha generation."""
    bp = STRATEGY_BLUEPRINTS.get(dataset_category)
    if bp is None:
        fold = dataset_category.casefold()
        for key, candidate in STRATEGY_BLUEPRINTS.items():
            if key.casefold() == fold:
                bp = candidate
                break
    if bp is None:
        bp = _DEFAULT_BLUEPRINT

    patterns = " | ".join(bp.fastexpr_patterns[:2])
    return (
        f"BOOK PRINCIPLES [{bp.category} — {bp.book_anchors}]: "
        f"Mechanism: {bp.economic_mechanisms} "
        f"Templates: {patterns}. "
        f"Guardrails: {bp.anti_patterns} "
        "Strict Targets: Sharpe>=1.58 (PowerPool>=1.0), Fitness>=1.0, "
        "Turnover<0.25, Margin>=5bps, SubUniv>=70%, ProdCorr<0.60 (hard <0.65)."
    )


def get_checker_principles_prompt(dataset_category: str) -> str:
    """Build compact validation & orthogonal refinement principles for the Checker."""
    bp = STRATEGY_BLUEPRINTS.get(dataset_category) or _DEFAULT_BLUEPRINT
    return (
        "CHECKER PRINCIPLES (Grinold-Kahn IR=IC*sqrt(BR), Kelly-Pruitt-Su Residualization, "
        f"Cont-Kukanov-Stoikov OFI, Bailey-López de Prado DSR/PBO): Domain={bp.category}. "
        "1) Cut high turnover (>=0.30) via decay<=5 or ts_mean(..., 10/21) or trade_when. "
        "2) Raise sub-universe Sharpe/balance via SUBINDUSTRY neut or Amihud/Cap control. "
        "3) If ProdCorr >= 0.60, NEVER tweak windows/decay; redesign via regression_neut "
        "against crowded Value/Volatility/Momentum factors or asset/OFI/disposition mechanisms."
    )


def prioritize_complementary_fields(
    fields: list[dict[str, Any]], *, dataset_category: str = ""
) -> list[dict[str, Any]]:
    """Reorder fields so natural economic pairs (up/dn, pos/neg, put/call) surface together."""
    bp = STRATEGY_BLUEPRINTS.get(dataset_category) or _DEFAULT_BLUEPRINT
    if not bp.preferred_pair_tokens or len(fields) < 2:
        return fields

    pair_hits: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for tok_a, tok_b in bp.preferred_pair_tokens:
        matches_a = [f for f in fields if f["id"] not in seen_ids and tok_a in f["id"].casefold()]
        matches_b = [f for f in fields if f["id"] not in seen_ids and tok_b in f["id"].casefold()]
        for fa, fb in zip(matches_a[:4], matches_b[:4], strict=False):
            for item in (fa, fb):
                if item["id"] not in seen_ids:
                    pair_hits.append(item)
                    seen_ids.add(item["id"])

    for f in fields:
        if f["id"] not in seen_ids:
            remaining.append(f)

    return pair_hits + remaining


class EpistemicLabel(StrEnum):
    """Distinguishes verified knowledge from observations, assumptions, and speculation."""

    DOCUMENTED_KNOWLEDGE = "DOCUMENTED_KNOWLEDGE"
    HISTORICAL_OBSERVATION = "HISTORICAL_OBSERVATION"
    REASONABLE_ASSUMPTION = "REASONABLE_ASSUMPTION"
    SPECULATION = "SPECULATION"


@dataclass(frozen=True)
class EconomicHypothesisSpec:
    """15-element structured economic hypothesis specification."""

    economic_mechanism: str
    economic_motivation: str
    supporting_evidence: str
    counterparty: str
    information_source: str
    expected_relationship: str
    expected_horizon: str
    observable_assumptions: str
    alternative_explanations: str
    failure_conditions: str
    falsification_criteria: str
    data_requirements: str
    research_contribution: str
    related_historical_experiments: str
    potential_confounders: str
    epistemic_labels: dict[str, EpistemicLabel] = field(default_factory=dict)


@dataclass(frozen=True)
class HypothesisAuditResult:
    """Result of auditing economic hypothesis rigor before allocating simulation budget."""

    passed: bool
    completeness_score: float
    missing_fields: list[str]
    unsupported_claims: list[str]
    epistemic_breakdown: dict[str, str]
    compute_justification: str


_REQUIRED_HYPOTHESIS_FIELDS: tuple[str, ...] = (
    "economic_mechanism",
    "economic_motivation",
    "supporting_evidence",
    "counterparty",
    "information_source",
    "expected_relationship",
    "expected_horizon",
    "observable_assumptions",
    "alternative_explanations",
    "failure_conditions",
    "falsification_criteria",
    "data_requirements",
    "research_contribution",
    "related_historical_experiments",
    "potential_confounders",
)

_WEAK_CLAIM_PATTERNS: tuple[str, ...] = (
    "magic",
    "just works",
    "high sharpe",
    "good correlation",
    "tbd",
    "todo",
    "n/a",
    "unknown",
    "trust me",
    "curve fit",
)


def validate_economic_hypothesis(
    spec: EconomicHypothesisSpec | dict[str, Any],
    *,
    min_completeness: float = 0.80,
) -> HypothesisAuditResult:
    """Validate that an economic hypothesis is falsifiable, grounded, and worth compute."""
    data = spec.__dict__ if isinstance(spec, EconomicHypothesisSpec) else dict(spec)
    missing: list[str] = []
    unsupported: list[str] = []
    epistemic: dict[str, str] = {}
    raw_labels = data.get("epistemic_labels") or {}

    for fname in _REQUIRED_HYPOTHESIS_FIELDS:
        val = str(data.get(fname) or "").strip()
        if len(val) < 8:
            missing.append(fname)
            continue
        low = val.lower()
        if any(pat in low for pat in _WEAK_CLAIM_PATTERNS):
            unsupported.append(f"{fname}: contains unsupported or vague placeholder language")
        if fname in raw_labels:
            label = raw_labels[fname]
            epistemic[fname] = label.value if isinstance(label, EpistemicLabel) else str(label)
        elif fname == "supporting_evidence":
            epistemic[fname] = EpistemicLabel.DOCUMENTED_KNOWLEDGE.value
        elif fname == "related_historical_experiments":
            epistemic[fname] = EpistemicLabel.HISTORICAL_OBSERVATION.value
        else:
            epistemic[fname] = EpistemicLabel.REASONABLE_ASSUMPTION.value

    present_count = len(_REQUIRED_HYPOTHESIS_FIELDS) - len(missing)
    score = round(present_count / len(_REQUIRED_HYPOTHESIS_FIELDS), 4)
    core_missing = [
        f
        for f in (
            "economic_mechanism",
            "counterparty",
            "falsification_criteria",
            "failure_conditions",
        )
        if f in missing
    ]
    passed = (score >= min_completeness) and not core_missing and not unsupported

    if passed:
        justification = (
            f"APPROVED FOR COMPUTE (completeness={score:.0%}): Mechanism='"
            f"{str(data.get('economic_mechanism', ''))[:80]}', "
            f"Counterparty='{str(data.get('counterparty', ''))[:60]}', "
            f"Falsification='{str(data.get('falsification_criteria', ''))[:60]}'."
        )
    else:
        reasons = []
        if core_missing:
            reasons.append(f"missing core fields {core_missing}")
        if missing:
            reasons.append(f"completeness={score:.0%} < {min_completeness:.0%}")
        if unsupported:
            reasons.append(f"unsupported claims={unsupported}")
        justification = f"REJECTED FOR COMPUTE: {'; '.join(reasons)}."

    return HypothesisAuditResult(
        passed=passed,
        completeness_score=score,
        missing_fields=missing,
        unsupported_claims=unsupported,
        epistemic_breakdown=epistemic,
        compute_justification=justification,
    )
