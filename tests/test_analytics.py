"""Phase 4 tests for offline research analytics and exact denominators."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from brainlab.analytics import generate_analytics_report
from brainlab.cli import app
from brainlab.decisions import Decision, EvaluationCompleteness
from brainlab.ledger import TrialLedger


def test_analytics_report_exact_denominators_and_missing_corr(tmp_path: Path) -> None:
    db_path = tmp_path / "trials.sqlite3"
    ledger = TrialLedger(db_path)

    # Trial 1: promoted, complete, baseline
    t1 = ledger.start_trial(
        session_id="s1",
        hypothesis_id="h1",
        family_id="fam_val",
        iteration=1,
        expression="rank(ebit / enterprise_value)",
        session_budget=20,
        daily_cap=20,
        hypothesis_cap=6,
        region="CHN",
        dataset_category="Fundamental",
    )
    ledger.record_http_attempt(t1, accepted=True, simulation_id="SIM1")
    ledger.finish_trial(t1, status="COMPLETED", alpha_id="A1", result={"alpha": "A1"})
    ledger.record_evaluation(
        t1,
        metrics={
            "sharpe": 2.2,
            "fitness": 1.4,
            "turnover": 0.12,
            "margin": 10.0,
            "sub_universe_sharpe": 1.8,
            "self_correlation": 0.2,
            "production_correlation": 0.4,
        },
        is_eligible=True,
        pyramid_tier="confirmed",
        decision=Decision.PROMOTE.value,
        diagnosis="ok",
        completeness=EvaluationCompleteness.COMPLETE.value,
        region="CHN",
        dataset_category="Fundamental",
    )

    # Trial 2: duplicate expression, missing prod_corr -> incomplete (must NOT count as ProdCorr=0!)
    t2 = ledger.start_trial(
        session_id="s1",
        hypothesis_id="h2",
        family_id="fam_val",
        iteration=2,
        parent_trial_id=t1,
        expression="rank(ebit / enterprise_value)",
        session_budget=20,
        daily_cap=20,
        hypothesis_cap=6,
        region="CHN",
        dataset_category="Fundamental",
    )
    ledger.record_http_attempt(t2, accepted=True, simulation_id="SIM2")
    ledger.finish_trial(t2, status="COMPLETED", alpha_id="A2", result={"alpha": "A2"})
    ledger.record_evaluation(
        t2,
        metrics={"sharpe": 1.7, "fitness": 1.1, "turnover": 0.15, "margin": 6.0},
        is_eligible=False,
        pyramid_tier="draft",
        decision=Decision.INCOMPLETE_DATA.value,
        diagnosis="missing prod corr",
        completeness=EvaluationCompleteness.INCOMPLETE_DATA.value,
        region="CHN",
        dataset_category="Fundamental",
    )

    # Trial 3: API error
    t3 = ledger.start_trial(
        session_id="s1",
        hypothesis_id="h3",
        family_id="fam_mom",
        iteration=1,
        expression="rank(close)",
        session_budget=20,
        daily_cap=20,
        hypothesis_cap=6,
        region="USA",
        dataset_category="Price Volume",
    )
    ledger.record_http_attempt(t3, accepted=False)
    ledger.finish_trial(t3, status="FAILED", alpha_id=None, result={"error": "500"})
    ledger.record_evaluation(
        t3,
        metrics={},
        is_eligible=False,
        pyramid_tier="draft",
        decision=Decision.STOP_ERROR.value,
        diagnosis="500 error",
        completeness=EvaluationCompleteness.API_ERROR.value,
        region="USA",
        dataset_category="Price Volume",
    )

    report = generate_analytics_report(ledger)
    assert report["unique_hypotheses"] == 3
    assert report["unique_expressions"] == 2
    assert report["unique_logical_trials"] == 3
    assert report["completed_simulations"] == 2
    # Only 1 of 3 logical trials completed evaluation
    assert report["evaluation_completion_rate"] == round(1 / 3, 4)
    # Sharpe & fitness pass rates over the 2 trials that have sharpe/fitness
    assert report["sharpe_pass_rate"] == 1.0
    assert report["fitness_pass_rate"] == 1.0
    assert report["joint_sharpe_fitness_pass_rate"] == 1.0
    # Only 1 trial had ProdCorr checked; missing ProdCorr on t2 is NOT counted as checked or 0!
    assert report["correlation_checks_requested"] == 1
    assert report["correlation_checks_completed"] == 1
    assert report["correlation_failure_rate_among_checked"] == 0.0
    assert report["duplicate_expression_rate"] == round(1 / 3, 4)
    assert report["missing_data_rate"] == round(1 / 3, 4)
    assert report["incomplete_and_failed_api_evaluations"]["incomplete_evaluations"] == 1
    assert report["incomplete_and_failed_api_evaluations"]["api_failed_evaluations"] == 1

    runner = CliRunner()
    cli_res = runner.invoke(app, ["analytics", "report", "--trial-db", str(db_path), "--json"])
    assert cli_res.exit_code == 0
    assert '"unique_logical_trials": 3' in cli_res.stdout
