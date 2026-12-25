"""Comprehensive tests for Phases 3-8: AST math, dataset intel, memory, stats, 7-role review."""

from __future__ import annotations

import random
from pathlib import Path

from typer.testing import CliRunner

from brainlab.agent_workflow import run_internal_review_roles
from brainlab.catalog import CatalogStore
from brainlab.cli import app
from brainlab.config import load_validated_thresholds
from brainlab.ledger import TrialLedger
from brainlab.llm import (
    AlphaIdea,
    CatalogField,
    CatalogOperator,
    SanitizedResearchContext,
    SimulationSettings,
)
from brainlab.principles import EconomicHypothesisSpec, validate_economic_hypothesis
from brainlab.research_auditor import (
    assess_research_similarity,
    benjamini_hochberg_fdr,
    block_bootstrap_sharpe,
    information_coefficient_stats,
    lag_autocorrelation_stats,
    pearson_correlation_stats,
    probability_of_backtest_overfitting,
    rigorous_deflated_sharpe_ratio,
    spearman_correlation_stats,
)
from brainlab.validation import canonicalize_expression, validate_idea


def _ctx() -> SanitizedResearchContext:
    return SanitizedResearchContext(
        theme="Earnings quality",
        catalog_fields=[
            CatalogField(
                field_id="fnd_ebit",
                dataset="fnd1",
                category="Fundamental",
                subcategory="Income",
                type="MATRIX",
                coverage=0.92,
                description="EBIT",
            ),
            CatalogField(
                field_id="fnd_assets",
                dataset="fnd1",
                category="Fundamental",
                subcategory="BalanceSheet",
                type="MATRIX",
                coverage=0.95,
                description="Total Assets",
            ),
        ],
        operator_catalog=[
            CatalogOperator(name="rank", description="Cross-sectional rank"),
            CatalogOperator(name="divide", description="Safe divide"),
            CatalogOperator(name="subtract", description="Subtract"),
            CatalogOperator(name="add", description="Add"),
            CatalogOperator(name="max", description="Max"),
            CatalogOperator(name="abs", description="Abs"),
            CatalogOperator(name="log", description="Log"),
            CatalogOperator(name="ts_mean", description="TS mean"),
            CatalogOperator(name="ts_delta", description="TS delta"),
            CatalogOperator(name="group_rank", description="Group rank"),
        ],
    )


def _idea(expr: str, fields: list[str] | None = None) -> AlphaIdea:
    return AlphaIdea(
        hypothesis="Operating profitability scaled by assets predicts cross-sectional returns.",
        inefficiency="Investors underreact to persistent operating profitability.",
        counterparty="Short-term momentum chasers and distressed multiple buyers.",
        horizon="21-63 trading days",
        expected_sign="Positive: higher EBIT/Assets predicts higher forward returns.",
        failure_conditions="Fails during speculative low-quality junk rallies.",
        falsification_test="Sharpe < 1.58 or turnover >= 0.30 or ProdCorr >= 0.60.",
        why_not_a_clone="Pairs asset-scaled EBIT with industry peer ranking.",
        expression=expr,
        fields=fields if fields is not None else ["fnd_ebit", "fnd_assets"],
        known_risks=["Growth/value factor rotation"],
        category_target="Regular",
        settings=SimulationSettings(
            instrumentType="EQUITY",
            region="USA",
            universe="TOP3000",
            delay=1,
            decay=3,
            neutralization="SUBINDUSTRY",
            truncation=0.02,
            language="FASTEXPR",
            pasteurization="ON",
            unitHandling="VERIFY",
            nanHandling="ON",
        ),
    )


def test_math_ast_catches_degenerate_domain_and_causality() -> None:
    cfg = load_validated_thresholds()[0].to_thresholds_dict()
    ctx = _ctx()

    res_deg = validate_idea(_idea("subtract(fnd_ebit, fnd_ebit)", ["fnd_ebit"]), ctx, cfg)
    assert not res_deg.passed
    assert any(i.code == "DEGENERATE_EXPRESSION" and i.location is not None for i in res_deg.issues)

    res_dom = validate_idea(_idea("log(-1) + rank(fnd_ebit)", ["fnd_ebit"]), ctx, cfg)
    assert not res_dom.passed
    assert any(i.code == "INVALID_MATH_DOMAIN" for i in res_dom.issues)

    res_caus = validate_idea(_idea("ts_mean(fnd_ebit, -5)", ["fnd_ebit"]), ctx, cfg)
    assert not res_caus.passed
    assert any(i.code == "TEMPORAL_CAUSALITY_VIOLATION" for i in res_caus.issues)

    res_const = validate_idea(_idea("rank(5)", ["fnd_ebit"]), ctx, cfg)
    assert not res_const.passed
    assert any(i.code == "CONSTANT_EXPRESSION" for i in res_const.issues)

    assert canonicalize_expression("add(fnd_assets, fnd_ebit)") == canonicalize_expression(
        "add(fnd_ebit, fnd_assets)"
    )


def test_economic_hypothesis_validation_rejects_vague_and_approves_rigorous() -> None:
    bad = validate_economic_hypothesis(
        {
            "economic_mechanism": "magic alpha",
            "counterparty": "tbd",
            "falsification_criteria": "high sharpe",
            "failure_conditions": "none",
        }
    )
    assert bad.passed is False
    assert "REJECTED FOR COMPUTE" in bad.compute_justification

    spec = EconomicHypothesisSpec(
        economic_mechanism="Operating cash flow scaled by assets captures earnings persistence.",
        economic_motivation="Investors fixate on GAAP net income and ignore accrual quality.",
        supporting_evidence=(
            "Sloan (1996) and Novy-Marx (2013) document accrual and profitability drift."
        ),
        counterparty="Retail and passive earnings-headline buyers.",
        information_source="Quarterly cash flow and balance sheet statements.",
        expected_relationship="Positive monotonic relation with 21-63d excess returns.",
        expected_horizon="21-63 trading days",
        observable_assumptions="Reporting lag <= 45 days; coverage >= 70%.",
        alternative_explanations="Leverage risk premium or sector concentration.",
        failure_conditions="Liquidity crunches or speculative low-quality rallies.",
        falsification_criteria="IS Sharpe < 1.58 or ProdCorr >= 0.60 or Turnover >= 0.30.",
        data_requirements="fnd_ebit, fnd_assets with >= 70% coverage.",
        research_contribution="Isolates asset-scaled operating margin within subindustry.",
        related_historical_experiments="Prior Fundamental quality family baseline.",
        potential_confounders="Market cap, beta, and sector momentum.",
    )
    good = validate_economic_hypothesis(spec)
    assert good.passed is True
    assert good.completeness_score == 1.0
    assert "APPROVED FOR COMPUTE" in good.compute_justification


def test_dataset_intelligence_high_coverage_alone_insufficient(tmp_path: Path) -> None:
    store = CatalogStore(tmp_path / "catalog.sqlite3")
    store.upsert_dataset_intelligence(
        "ds_leaky",
        definition="Restated annual accounting dataset",
        coverage=0.98,
        reporting_delay_days=60,
        regional_applicability="USA",
        lookahead_bias_risk="HIGH",
        revision_risk="HIGH",
    )
    suit = store.evaluate_dataset_suitability(
        "ds_leaky", hypothesis_horizon_days=21, region="USA", min_coverage=0.70
    )
    assert suit["suitable"] is False
    assert "HIGH_LOOKAHEAD_BIAS_RISK" in suit["reasons"]
    assert any("REPORTING_DELAY_EXCEEDS_HORIZON" in r for r in suit["reasons"])
    assert store.is_dataset_intelligence_stale("ds_leaky", max_age_hours=24) is False
    assert store.is_dataset_intelligence_stale("ds_missing", max_age_hours=24) is True


def test_persistent_research_memory_and_cli_brief(tmp_path: Path) -> None:
    db = tmp_path / "trials.sqlite3"
    ledger = TrialLedger(db)
    ledger.register_research_family(
        "fam_accrual",
        factor_family="QUALITY",
        description="Cash conversion vs accruals",
        canonical_mechanism="Accrual anomaly",
        region="USA",
    )
    assert ledger.get_research_family("fam_accrual")["factor_family"] == "QUALITY"

    mid = ledger.record_research_memory(
        memory_type="METHODOLOGY_FAILURE",
        title="Raw earnings yield hits high ProdCorr",
        content="Raw cap-scaled earnings yield exceeded 0.80 ProdCorr in USA TOP3000.",
        family_id="fam_accrual",
        dataset_category="Fundamental",
        region="USA",
        tags="prodcorr value quality",
        evidence_provenance="trial_101",
    )
    assert mid >= 1
    hits = ledger.query_research_memory("ProdCorr", family_id="fam_accrual")
    assert len(hits) == 1
    brief = ledger.pre_investigation_brief("ProdCorr", family_id="fam_accrual", region="USA")
    assert brief["already_investigated"] is True

    runner = CliRunner()
    cli_res = runner.invoke(
        app,
        [
            "agent",
            "memory-brief",
            "--topic",
            "ProdCorr",
            "--family-id",
            "fam_accrual",
            "--trial-db",
            str(db),
        ],
    )
    assert cli_res.exit_code == 0
    assert "CHECK_PRIOR_FINDINGS_BEFORE_SIMULATING" in cli_res.stdout


def test_four_level_research_similarity_and_replication() -> None:
    prior = [
        {
            "trial_id": 1,
            "expression": "rank(ts_mean(fnd_ebit, 21))",
            "hypothesis": "EBIT persistence",
            "fields": ["fnd_ebit"],
        }
    ]
    # Cosmetic parameter variation (21 -> 42)
    sim = assess_research_similarity(
        "rank(ts_mean(fnd_ebit, 42))", "EBIT persistence", prior, candidate_fields=["fnd_ebit"]
    )
    assert sim.is_duplicate is True
    assert sim.cosmetic_variation is True
    assert sim.similarity_level == "STRUCTURAL"

    # Justified replication is explicitly allowed
    rep = assess_research_similarity(
        "rank(ts_mean(fnd_ebit, 21))",
        "EBIT persistence",
        prior,
        candidate_fields=["fnd_ebit"],
        is_justified_replication=True,
    )
    assert rep.exact_match is True
    assert rep.is_duplicate is False


def test_statistical_rigor_null_noise_and_known_effect_recovery() -> None:
    rng = random.Random(12345)
    # 1. Null noise: no spurious significance
    noise_x = [rng.gauss(0.0, 1.0) for _ in range(120)]
    noise_y = [rng.gauss(0.0, 1.0) for _ in range(120)]
    null_corr = pearson_correlation_stats(noise_x, noise_y)
    assert null_corr.status == "COMPUTED"
    assert null_corr.p_value is not None and null_corr.p_value > 0.05

    # High trial count deflates noise Sharpe
    noise_rets = [rng.gauss(0.0002, 0.01) for _ in range(252)]
    dsr_noise = rigorous_deflated_sharpe_ratio(noise_rets, n_trials=200)
    assert dsr_noise.status == "COMPUTED"
    assert dsr_noise.value is not None and dsr_noise.value < 0.50

    # 2. Known effect recovery
    sig = [i / 50.0 for i in range(60)]
    fwd = [2.0 * s + rng.gauss(0.0, 0.05) for s in sig]
    rec = pearson_correlation_stats(sig, fwd)
    assert rec.value is not None and rec.value > 0.95
    assert rec.p_value is not None and rec.p_value < 0.001

    sp = spearman_correlation_stats(sig, fwd)
    assert sp.value is not None and sp.value > 0.95
    ic = information_coefficient_stats(sig, fwd)
    assert ic.value is not None and ic.value > 0.95
    acf = lag_autocorrelation_stats(sig, lag=1)
    assert acf.status == "COMPUTED" and acf.value is not None and acf.value > 0.80

    # Strong positive synthetic returns -> block bootstrap CI > 0
    pos_rets = [0.0015 + rng.gauss(0.0, 0.005) for _ in range(252)]
    bb = block_bootstrap_sharpe(pos_rets, block_size=21, n_boot=200, seed=7)
    assert bb.status == "COMPUTED"
    assert bb.confidence_interval is not None and bb.confidence_interval[0] > 1.0

    # 3. Insufficient data returns INSUFFICIENT_DATA without fabrication
    short_dsr = rigorous_deflated_sharpe_ratio([0.01, -0.01, 0.02], n_trials=5)
    assert short_dsr.status == "INSUFFICIENT_DATA"
    assert short_dsr.value is None

    # 4. Benjamini-Hochberg FDR and PBO
    fdr = benjamini_hochberg_fdr([0.001, 0.01, 0.25, 0.80], alpha=0.05)
    assert fdr["rejected_indices"] == [0, 1]
    pbo = probability_of_backtest_overfitting(
        [
            [1.8, 1.9, 0.1, 0.2],
            [1.2, 1.3, 1.4, 1.5],
            [0.5, 0.6, 1.7, 1.6],
        ]
    )
    assert pbo.status == "COMPUTED"
    assert pbo.value is not None and 0.0 <= pbo.value <= 1.0


def test_internal_seven_role_review(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    idea = _idea("group_rank(divide(fnd_ebit, max(fnd_assets, 1.0)), subindustry)")
    review = run_internal_review_roles(
        idea, _ctx(), ledger=ledger, family_id="fam_qual", dataset_category="Fundamental"
    )
    assert review["approved_for_simulation"] is True
    assert set(review["roles"].keys()) == {
        "economic_researcher",
        "dataset_analyst",
        "mathematical_reviewer",
        "experimental_designer",
        "statistical_reviewer",
        "critical_reviewer",
        "research_archivist",
    }
