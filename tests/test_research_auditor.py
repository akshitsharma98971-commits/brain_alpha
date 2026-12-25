"""Tests for factor-family classification, sign-flip auditing, DSR, and audit report rendering."""

from __future__ import annotations

from brainlab.research_auditor import (
    BatchAuditReport,
    TrialRecord,
    audit_sign_flip_pairs,
    canonical_settings_key,
    classify_factor_families,
    deflated_sharpe_ratio_estimate,
    detect_dataset_vs_factor_redundancy,
    render_batch_audit_markdown,
)


def test_classify_factor_families_and_dataset_redundancy() -> None:
    fams = classify_factor_families(
        "subtract(group_rank(ts_rank(mdl175_roaebit, 252), industry), "
        "group_rank(ts_mean(oth561_basic_stat_buy_portfolio_num, 21), industry))"
    )
    assert "QUALITY" in fams
    assert "INSTITUTIONAL_FLOW" in fams

    summary = detect_dataset_vs_factor_redundancy(
        [
            ("Model", "group_rank(ts_rank(mdl175_roaebit, 252), industry)", None),
            (
                "Other",
                "group_rank(ts_mean(vec_avg(composite_fundamental_score), 21), industry)",
                None,
            ),
        ]
    )
    assert summary["dataset_diversity_exceeds_factor_diversity"] is True
    assert summary["overlapping_families"]["QUALITY"] == ["Model", "Other"]


def test_audit_sign_flip_pairs_detects_symmetric_cost_drag() -> None:
    neut, skey = canonical_settings_key('{"neutralization": "STATISTICAL", "decay": 5}')
    trials = [
        TrialRecord(
            trial_id=1,
            alpha_id="POS1",
            expression="vector_neut(add(a, b), ts_rank(returns, 63))",
            neutralization=neut,
            settings_key=skey,
            sharpe=0.89,
            fitness=0.31,
            turnover=0.2365,
            returns=0.0279,
            margin=2.36,
        ),
        TrialRecord(
            trial_id=2,
            alpha_id="NEG1",
            expression="vector_neut(reverse(add(a, b)), ts_rank(returns, 63))",
            neutralization=neut,
            settings_key=skey,
            sharpe=-5.74,
            fitness=-5.04,
            turnover=0.2378,
            returns=-0.1836,
            margin=-15.44,
        ),
        TrialRecord(
            trial_id=3,
            alpha_id="POS2",
            expression="add(c, d)",
            neutralization=neut,
            settings_key=skey,
            sharpe=1.07,
            fitness=0.53,
            turnover=0.0602,
            returns=0.0301,
            margin=9.99,
        ),
        TrialRecord(
            trial_id=4,
            alpha_id="NEG2",
            expression="reverse(add(c, d))",
            neutralization=neut,
            settings_key=skey,
            sharpe=-4.19,
            fitness=-4.01,
            turnover=0.0602,
            returns=-0.1143,
            margin=-37.97,
        ),
    ]
    summary = audit_sign_flip_pairs(trials)
    assert summary.pair_count == 2
    assert summary.asymmetric_count == 2
    assert summary.cost_intercept is not None and 0.02 < summary.cost_intercept < 0.04
    assert summary.cost_slope is not None and summary.cost_slope > 0.15
    assert summary.cost_r2 is not None and summary.cost_r2 > 0.99
    assert "STATISTICAL" in summary.by_neutralization


def test_deflated_sharpe_ratio_penalizes_multiple_testing() -> None:
    dsr_single = deflated_sharpe_ratio_estimate(2.0, n_trials=1, n_obs=1260)
    dsr_many = deflated_sharpe_ratio_estimate(2.0, n_trials=500, n_obs=1260)
    assert 0.99 < dsr_single <= 1.0
    assert 0.0 <= dsr_many < dsr_single


def test_render_batch_audit_markdown_contains_all_ten_sections() -> None:
    md = render_batch_audit_markdown(
        BatchAuditReport(
            title="Test Audit",
            research_hypothesis="h",
            economic_mechanism="e",
            underlying_factor_family="f",
            potential_redundancy="r",
            statistical_evidence="s",
            confounding_variables="c",
            data_limitations="d",
            robustness_findings="b",
            alternative_explanations="a",
            final_assessment="UNSUPPORTED",
        )
    )
    for label in (
        "Research hypothesis:",
        "Economic mechanism:",
        "Underlying factor family:",
        "Potential redundancy:",
        "Statistical evidence:",
        "Confounding variables:",
        "Data limitations:",
        "Robustness findings:",
        "Alternative explanations:",
        "Final research assessment:",
    ):
        assert label in md
