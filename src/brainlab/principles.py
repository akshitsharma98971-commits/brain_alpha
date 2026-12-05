"""Runtime Quant Principles Engine distilled from core quantitative finance literature."""

from __future__ import annotations

from dataclasses import dataclass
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
            "Penman (Financial Statement Analysis), O'Glove (Quality of Earnings), "
            "Schilit (Financial Shenanigans), Gray & Carlisle (Quantitative Value), "
            "Fama & French (Five-Factor Profitability/Investment)"
        ),
        economic_mechanisms=(
            "Earnings backed by operating cash flow persist while accrual-bloated GAAP earnings "
            "mean-revert; conservative asset growth and rising ROIC/margins are underpriced "
            "by short-horizon headline EPS buyers."
        ),
        fastexpr_patterns=(
            "group_neutralize(subtract(rank(cash_flow), rank(accrual_or_debt)), subindustry)",
            "ts_delta(group_rank(profitability_or_margin, industry), 63)",
            "group_zscore(divide(cash_metric, max(abs(scale_metric), 0.0001)), subindustry)",
        ),
        anti_patterns=(
            "Never use raw unscaled dollar levels; avoid rank(zscore(x)); "
            "neutralize accounting ratios by subindustry."
        ),
        preferred_pair_tokens=(
            ("cash", "accrual"),
            ("cfo", "income"),
            ("ebit", "asset"),
            ("margin", "debt"),
            ("roic", "growth"),
        ),
    ),
    "Earnings": StrategyBlueprint(
        category="Earnings",
        book_anchors=(
            "Tulchinsky (Finding Alphas), Ball & Brown PEAD, "
            "Chan (Algorithmic Trading), Kahneman & Tversky (Anchoring/Underreaction)"
        ),
        economic_mechanisms=(
            "Post-earnings announcement drift (PEAD): investors underreact to genuine "
            "cash/revenue surprises and over-extrapolate one-off GAAP beats over 21-63d."
        ),
        fastexpr_patterns=(
            "ts_mean(group_rank(surprise_metric, industry), 21)",
            "group_neutralize(subtract(rank(actual), rank(prior_or_expected)), subindustry)",
        ),
        anti_patterns=(
            "Avoid raw noisy 1-day spikes without ts_mean/decay; watch single-year concentration."
        ),
        preferred_pair_tokens=(("surprise", "prior"), ("eps", "rev"), ("actual", "est")),
    ),
    "Analyst": StrategyBlueprint(
        category="Analyst",
        book_anchors=(
            "Grinold & Kahn (Active Portfolio Management), Gray & Vogel (Quantitative Momentum), "
            "Tulchinsky (Finding Alphas), Thaler (Behavioral Underreaction)"
        ),
        economic_mechanisms=(
            "Analyst revision momentum & dispersion: analysts anchor to stale estimates and "
            "revise incrementally; up-vs-down breadth predicts sustained drift over 21-63d."
        ),
        fastexpr_patterns=(
            "group_neutralize(divide(subtract(up_rev, dn_rev), "
            "max(add(abs(up_rev), abs(dn_rev)), 0.0001)), subindustry)",
            "ts_mean(subtract(rank(fy1_est), rank(fy2_or_prior_est)), 5)",
            "group_rank(ts_delta(estimate_field, 21), industry)",
        ),
        anti_patterns=(
            "Never use unsmoothed daily noisy ratios with decay=0; "
            "smooth with ts_mean(..., 5) or decay 3-5."
        ),
        preferred_pair_tokens=(
            ("up", "dn"),
            ("raising", "lowering"),
            ("fy1", "fy2"),
            ("short", "long"),
            ("7d", "30d"),
        ),
    ),
    "Model": StrategyBlueprint(
        category="Model",
        book_anchors=(
            "Grinold & Kahn (Fundamental Law IR=IC*sqrt(BR)), López de Prado (AFML), "
            "Bali, Engle & Murray (Empirical Asset Pricing), Ilmanen (Expected Returns)"
        ),
        economic_mechanisms=(
            "Cross-model divergence & factor residualization: pairing orthogonal quality, "
            "valuation, and momentum signals or neutralizing against crowded factors "
            "raises Information Ratio while lowering production correlation."
        ),
        fastexpr_patterns=(
            "group_neutralize(subtract(rank(quality_model), rank(accrual_model)), subindustry)",
            "regression_neut(rank(primary_model), rank(risk_or_size_proxy))",
            "ts_zscore(ts_mean(model_signal, 5), 63)",
        ),
        anti_patterns=(
            "Never wrap single-field rank(zscore(x)); pair orthogonal dimensions or 21-63d delta."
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
            "Sinclair (Volatility Trading), Natenberg (Option Volatility & Pricing), "
            "Gatheral (Volatility Surface), Hull (Derivatives), Taleb (Dynamic Hedging)"
        ),
        economic_mechanisms=(
            "Implied-vs-realized volatility spread, put-call skew steepness, and term-structure "
            "inversion reflect informed hedging demand and variance risk premia."
        ),
        fastexpr_patterns=(
            "ts_mean(group_neutralize(subtract(rank(iv_put), rank(iv_call)), industry), 5)",
            "ts_zscore(ts_mean(skew_or_iv_spread, 5), 63)",
        ),
        anti_patterns=(
            "Options IV/skew fields have high daily turnover (>0.50); "
            "always smooth with ts_mean(..., 5/10) and decay 3-5."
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
            "D'Avolio short-sale constraints, Ilmanen (Expected Returns), "
            "Narang (Inside the Black Box), Amen & Denev (Alternative Data)"
        ),
        economic_mechanisms=(
            "Borrow utilization and rising short interest identify informed bearish conviction "
            "and short-squeeze fragility relative to peers."
        ),
        fastexpr_patterns=(
            "group_neutralize(ts_delta(rank(short_metric), 21), subindustry)",
            "ts_mean(subtract(rank(short_current), rank(short_prior)), 5)",
        ),
        anti_patterns=(
            "Short interest updates biweekly/monthly; avoid windows <=5 on slow levels."
        ),
        preferred_pair_tokens=(("short", "prior"), ("utilization", "fee"), ("supply", "demand")),
    ),
    "News": StrategyBlueprint(
        category="News",
        book_anchors=(
            "Amen & Denev (Alternative Data), Tetlock (Superforecasting), "
            "Kahneman (Attention/Salience), Silver (Signal and the Noise)"
        ),
        economic_mechanisms=(
            "Media tone vs attention dispersion: positive sentiment drift with moderate coverage "
            "signals underreaction, whereas extreme attention spikes mean-revert."
        ),
        fastexpr_patterns=(
            "ts_mean(group_neutralize(subtract(rank(vec_avg(pos)), rank(vec_avg(neg))), "
            "sector), 10)",
            "ts_zscore(ts_mean(vec_avg(sentiment_field), 5), 63)",
        ),
        anti_patterns=(
            "News vectors MUST use vec_avg/vec_sum and ts_mean(5-21) + decay 3-5 to curb turnover."
        ),
        preferred_pair_tokens=(("positive", "negative"), ("pos", "neg"), ("fast", "slow")),
    ),
    "Sentiment": StrategyBlueprint(
        category="Sentiment",
        book_anchors="Kahneman & Tversky, Thaler (Behavioral Finance), Shiller, Amen & Denev",
        economic_mechanisms=(
            "Crowd optimism/pessimism divergence and sentiment trend shifts create predictable "
            "overreaction reversals or slow diffusion drift."
        ),
        fastexpr_patterns=(
            "ts_mean(group_neutralize(subtract(rank(pos_bull), rank(neg_bear)), industry), 10)",
            "ts_zscore(ts_mean(sentiment_field, 5), 63)",
        ),
        anti_patterns="Always smooth daily sentiment with ts_mean(..., 5/10) and decay 3-5.",
        preferred_pair_tokens=(("positive", "negative"), ("bull", "bear"), ("up", "down")),
    ),
    "Institutions": StrategyBlueprint(
        category="Institutions",
        book_anchors="Chincarini & Kim (QEPM), Gompers/Metrick institutional demand, Narang",
        economic_mechanisms=(
            "Slow institutional accumulation vs crowded ownership: rising breadth of "
            "ownership predicts persistent demand while extreme crowding faces unwind risk."
        ),
        fastexpr_patterns=(
            "group_neutralize(ts_delta(rank(inst_ownership), 63), subindustry)",
            "subtract(rank(inst_buyers), rank(inst_sellers))",
        ),
        anti_patterns="Ownership data updates slowly; use 21-126d windows and turnover >= 0.01.",
        preferred_pair_tokens=(("buy", "sell"), ("inflow", "outflow"), ("long", "short")),
    ),
    "Insiders": StrategyBlueprint(
        category="Insiders",
        book_anchors="Lakonishok & Lee insider trading, Tortoriello, Finding Alphas",
        economic_mechanisms=(
            "Cluster insider buying signals management valuation conviction, whereas routine "
            "option-exercise selling is noisy."
        ),
        fastexpr_patterns=(
            "ts_mean(group_rank(insider_buy_metric, industry), 21)",
            "group_neutralize(subtract(rank(insider_buy), rank(insider_sell)), sector)",
        ),
        anti_patterns="Insider events are sparse; smooth 21-63d and avoid single-year spikes.",
        preferred_pair_tokens=(("buy", "sell"), ("purchase", "sale")),
    ),
    "Price Volume": StrategyBlueprint(
        category="Price Volume",
        book_anchors=(
            "Harris (Trading and Exchanges), Lehalle & Laruelle (Market Microstructure), "
            "Kissell (Algorithmic Trading Methods), Pole (Statistical Arbitrage), "
            "Isichenko (QPM), Chan (Algorithmic Trading)"
        ),
        economic_mechanisms=(
            "Liquidity-conditioned microstructure efficiency and residual mean reversion: "
            "high-turnover intraday/volume imbalances must be smoothed and orthogonalized "
            "to survive costs and avoid crowded momentum/reversal."
        ),
        fastexpr_patterns=(
            "ts_mean(group_neutralize(subtract(rank(eff_ratio), rank(vol_proxy)), "
            "subindustry), 10)",
            "regression_neut(ts_mean(rank(signal), 10), rank(volatility_or_adv_proxy))",
        ),
        anti_patterns=(
            "STRICT: Raw price/volume fields have 80-150% turnover and >0.70 prod_corr. "
            "ALWAYS wrap in ts_mean(..., 10/21) with decay=5."
        ),
        preferred_pair_tokens=(("vwap", "close"), ("volume", "volatility"), ("high", "low")),
    ),
    "Risk": StrategyBlueprint(
        category="Risk",
        book_anchors=(
            "Ilmanen (Expected Returns), Ang-Hodrick low-vol anomaly, "
            "Joshi & Wilmott (Mathematical Finance), Bali-Engle-Murray"
        ),
        economic_mechanisms=(
            "Low idiosyncratic volatility & low downside beta outperform high-lottery-beta "
            "stocks on a risk-adjusted basis due to leverage constraints."
        ),
        fastexpr_patterns=(
            "group_neutralize(subtract(rank(upside_vol), rank(downside_risk)), subindustry)",
            "ts_delta(group_rank(risk_factor, industry), 21)",
        ),
        anti_patterns="Slow risk factors can have turnover < 0.01; combine with 21d ts_delta.",
        preferred_pair_tokens=(("upside", "downside"), ("idio", "beta"), ("vol", "skew")),
    ),
}

_DEFAULT_BLUEPRINT = StrategyBlueprint(
    category="General",
    book_anchors=(
        "Tulchinsky (Finding Alphas), Grinold & Kahn (Active Portfolio Management), "
        "López de Prado (AFML), Narang (Inside the Black Box), Chan (Algorithmic Trading)"
    ),
    economic_mechanisms=(
        "Cross-sectional mispricing from slow information diffusion, peer-relative dispersion, "
        "or structural liquidity friction."
    ),
    fastexpr_patterns=(
        "group_neutralize(subtract(rank(signal_a), rank(signal_b)), subindustry)",
        "ts_mean(group_rank(ts_delta(signal_a, 21), industry), 5)",
    ),
    anti_patterns="No rank(zscore(x)), no raw unscaled levels, no unsmoothed noisy daily fields.",
)


def get_principles_prompt(dataset_category: str, theme: str = "") -> str:
    """Build a compact, book-grounded research blueprint for the Generator AI."""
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
        "Target: Sharpe>=1.58 (PowerPool>=1.0), Fitness>=1.0, "
        "Turnover<0.25, Margin>=5bps, ProdCorr<0.65."
    )


def get_checker_principles_prompt(dataset_category: str) -> str:
    """Build compact validation & orthogonal refinement principles for the Checker AI."""
    bp = STRATEGY_BLUEPRINTS.get(dataset_category) or _DEFAULT_BLUEPRINT
    return (
        "CHECKER PRINCIPLES (Grinold-Kahn IR=IC*sqrt(BR), López de Prado AFML, "
        f"Pardo Walk-Forward, Chan Costs): Domain={bp.category} ({bp.book_anchors}). "
        "1) Cut high turnover (>=0.30) via decay<=5 or ts_mean(..., 5/10/21). "
        "2) Raise sub-universe Sharpe/balance via SUBINDUSTRY neutralization or regression_neut. "
        "3) Strengthen weak IC (0.75..1.57) by pairing an orthogonal spread or 21-63d ts_delta, "
        "NEVER by sweeping windows or tuning parameters to lower ProdCorr."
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
