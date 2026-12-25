"""Regression tests reproducing audited defects before & after Phase 1-5 repairs."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

from brainlab.ledger import TrialLedger
from brainlab.simulator import BrainSimulator, SimulationTask
from brainlab.validation import evaluate_gates, load_thresholds


def _sample_idea_dict() -> dict[str, Any]:
    return {
        "expression": "rank(ts_mean(close, 21))",
        "hypothesis": "Test economic hypothesis",
        "inefficiency": "Slow information diffusion",
        "counterparty": "Retail noise traders",
        "horizon": "21 trading days",
        "expected_sign": "Positive",
        "failure_conditions": "Fails if ProdCorr >= 0.60",
        "falsification_test": "Sharpe >= 1.58 and ProdCorr < 0.60",
        "why_not_a_clone": "Distinct test expression",
        "known_risks": ["Turnover"],
        "category_target": "Regular",
        "dataset_category": "Price Volume",
        "fields": ["close"],
        "settings": {
            "instrumentType": "EQUITY",
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "language": "FASTEXPR",
            "decay": 5,
            "neutralization": "SUBINDUSTRY",
            "truncation": 0.02,
            "pasteurization": "ON",
            "unitHandling": "VERIFY",
            "nanHandling": "ON",
            "maxPosition": "OFF",
            "maxTrade": "ON",
            "testPeriod": "P0Y0M0D",
            "visualization": False,
        },
    }


def test_repro_ledger_record_evaluation_idempotency_and_transition(tmp_path: Path) -> None:
    """Repeated record_evaluation on one trial must not duplicate pyramid counters."""
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    sid = ledger.new_session_id()
    ledger.upsert_hypothesis(
        hypothesis_id="h1",
        theme="test",
        hypothesis="test hyp",
        dataset_category="Price Volume",
    )
    tid = ledger.start_trial(
        session_id=sid,
        hypothesis_id="h1",
        session_budget=10,
        daily_cap=10,
        hypothesis_cap=6,
        region="USA",
        delay=1,
        dataset_category="Price Volume",
    )
    metrics = {"sharpe": 2.0, "fitness": 1.5, "turnover": 0.15, "margin": 10.0}
    ledger.record_evaluation(
        tid,
        metrics=metrics,
        is_eligible=False,
        pyramid_tier="draft",
        decision="REFINE",
        diagnosis="Needs work",
        region="USA",
        delay=1,
        dataset_category="Price Volume",
    )
    ledger.record_evaluation(
        tid,
        metrics=metrics,
        is_eligible=True,
        pyramid_tier="confirmed",
        decision="PROMOTE",
        diagnosis="Passed",
        region="USA",
        delay=1,
        dataset_category="Price Volume",
    )
    cov = ledger.pyramid_coverage()
    assert len(cov) == 1
    row = cov[0]
    # Exact trial count is 1: must be confirmed=1, passed=1, draft=0, rejected=0
    assert row["confirmed_count"] == 1
    assert row["passed_count"] == 1
    assert row["draft_count"] == 0
    assert row["rejected_count"] == 0


def test_repro_missing_yearly_share_blocks_hard_gate() -> None:
    """Missing max_single_year_pnl_share must yield passed=None (not True) on hard gate."""
    cfg = load_thresholds(Path("config/thresholds.yaml"))
    metrics = {
        "sharpe": 2.2,
        "fitness": 1.6,
        "turnover": 0.12,
        "margin": 12.0,
        "self_correlation": 0.20,
        "production_correlation": 0.45,
        "sub_universe_sharpe": 1.7,
        "max_single_year_pnl_share": None,
    }
    gates = evaluate_gates(metrics, "Regular", cfg)
    yr_gate = next(g for g in gates if g.code == "SINGLE_YEAR_PNL_SHARE")
    assert yr_gate.passed is None
    assert yr_gate.hard_gate is True


def test_repro_batch_fallback_budget_double_counting(tmp_path: Path) -> None:
    """HTTP 400 batch fallback must not consume 2x daily/session budget for 2 logical tasks."""
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    from brainlab.llm import AlphaIdea

    idea = AlphaIdea.model_validate(_sample_idea_dict())
    tasks = [
        SimulationTask(
            candidate_index=0, idea=idea, hypothesis_id="h1", dataset_category="Price Volume"
        ),
        SimulationTask(
            candidate_index=1, idea=idea, hypothesis_id="h2", dataset_category="Price Volume"
        ),
    ]

    resp_400 = MagicMock()
    resp_400.status_code = 400
    resp_400.text = '{"detail": "Batch rejected"}'
    http_err = requests.HTTPError("400 Client Error", response=resp_400)

    client = MagicMock()
    client.request.side_effect = [
        http_err,  # batch POST fails 400
        MagicMock(status_code=201, headers={"Location": "/simulations/sim1"}),
        MagicMock(status_code=200, json=lambda: {"status": "COMPLETE", "alpha": "A1"}),
        MagicMock(status_code=201, headers={"Location": "/simulations/sim2"}),
        MagicMock(status_code=200, json=lambda: {"status": "COMPLETE", "alpha": "A2"}),
    ]

    sim = BrainSimulator(client, ledger=ledger, stop_file=tmp_path / "STOP")
    sid = ledger.new_session_id()
    results = sim.simulate_batch(
        tasks,
        session_id=sid,
        session_budget=2,  # Exact budget for 2 logical experiments!
        daily_cap=2,
        hypothesis_cap=6,
        batch_size=2,
        concurrency=1,
    )
    assert all(r.get("ok") for r in results), (
        f"Expected both fallback sims to succeed within budget=2, got: {results}"
    )



def _full_passing_metrics() -> dict[str, float]:
    return {
        "sharpe": 2.15,
        "fitness": 1.35,
        "turnover": 0.14,
        "returns": 0.18,
        "margin": 8.5,
        "drawdown": 0.08,
        "sub_universe_sharpe": 1.75,
        "recent_sharpe": 1.80,
        "self_correlation": 0.22,
        "production_correlation": 0.42,
        "max_single_year_pnl_share": 0.28,
    }


def _full_passing_platform_checks() -> dict[str, bool]:
    return {
        "sub_universe_sharpe_check": True,
        "is_ladder_check": True,
        "concentrated_weight_check": True,
    }


def _mock_passing_alpha_client() -> Any:
    class _Client:
        def request(self, method: str, path: str, **kwargs: Any) -> Any:
            if path == "/alphas/ALPHA_PASS":
                return MagicMock(
                    status_code=200,
                    content=b"{}",
                    headers={},
                    json=lambda: {
                        "id": "ALPHA_PASS",
                        "is": {
                            "sharpe": 2.15,
                            "fitness": 1.35,
                            "turnover": 0.14,
                            "returns": 0.18,
                            "margin": 0.00085,
                            "drawdown": 0.08,
                            "checks": [
                                {
                                    "name": "LOW_SUB_UNIVERSE_SHARPE",
                                    "value": 1.75,
                                    "result": "PASS",
                                },
                                {"name": "IS_LADDER_SHARPE", "value": 2.1, "result": "PASS"},
                                {"name": "CONCENTRATED_WEIGHT", "result": "PASS"},
                            ],
                        },
                        "recordsets": [
                            {
                                "name": "yearly-stats",
                                "href": "/alphas/ALPHA_PASS/recordsets/yearly-stats",
                            }
                        ],
                    },
                )
            if path == "/alphas/ALPHA_PASS/check":
                return MagicMock(
                    status_code=200,
                    content=b"{}",
                    headers={},
                    json=lambda: {
                        "is": {
                            "checks": [
                                {
                                    "name": "LOW_SUB_UNIVERSE_SHARPE",
                                    "value": 1.75,
                                    "result": "PASS",
                                },
                                {"name": "IS_LADDER_SHARPE", "value": 2.1, "result": "PASS"},
                                {"name": "CONCENTRATED_WEIGHT", "result": "PASS"},
                            ]
                        }
                    },
                )
            if path == "/alphas/ALPHA_PASS/correlations/prod":
                return MagicMock(
                    status_code=200, content=b"{}", headers={}, json=lambda: {"max": 0.42}
                )
            if path == "/alphas/ALPHA_PASS/correlations/self":
                return MagicMock(
                    status_code=200,
                    content=b"{}",
                    headers={},
                    json=lambda: {"value": 0.22, "correlation": 0.22},
                )
            if path == "/alphas/ALPHA_PASS/recordsets/yearly-stats":
                return MagicMock(
                    status_code=200,
                    content=b"{}",
                    headers={},
                    json=lambda: {
                        "schema": {"properties": [{"name": "year"}, {"name": "pnl"}]},
                        "records": [
                            [2020, 100.0],
                            [2021, 110.0],
                            [2022, 95.0],
                            [2023, 105.0],
                        ],
                    },
                )
            return MagicMock(status_code=404, content=b"", headers={}, json=lambda: {})

    return _Client()


def test_wave_runner_promotes_fully_populated_passing_candidate(tmp_path: Path) -> None:
    from brainlab.config import load_validated_thresholds
    from brainlab.decisions import Decision, EvaluationCompleteness
    from brainlab.llm import AlphaIdea
    from scripts.wave_runner import evaluate_wave_candidate_live

    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    cfg, cfg_hash = load_validated_thresholds()
    idea = AlphaIdea.model_validate(_sample_idea_dict())
    outcome, _raw = evaluate_wave_candidate_live(
        client=_mock_passing_alpha_client(),
        alpha_id="ALPHA_PASS",
        idea=idea,
        thresholds_cfg=cfg,
        config_hash=cfg_hash,
        ledger=ledger,
        dataset_category="Fundamental",
        hypothesis_id="h_pass",
    )
    assert outcome.decision == Decision.PROMOTE
    assert outcome.completeness == EvaluationCompleteness.COMPLETE
    assert outcome.is_eligible is True
    assert outcome.metrics["max_single_year_pnl_share"] is not None
    assert outcome.metrics["max_single_year_pnl_share"] <= 0.40


def test_missing_yearly_statistics_remains_incomplete_and_ineligible() -> None:
    from brainlab.decisions import Decision, EvaluationCompleteness
    from brainlab.evaluator import evaluate_metrics_offline

    metrics = _full_passing_metrics()
    metrics["max_single_year_pnl_share"] = None
    outcome = evaluate_metrics_offline(metrics=metrics, category_target="Regular")
    assert outcome.decision == Decision.INCOMPLETE_DATA
    assert outcome.completeness == EvaluationCompleteness.INCOMPLETE_DATA
    assert outcome.is_eligible is False
    assert "max_single_year_pnl_share" in outcome.diagnostics.missing_metrics


def test_promoted_candidate_increments_passed_and_rejection_to_promotion_updates(
    tmp_path: Path,
) -> None:
    from brainlab.decisions import Decision

    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    tid = ledger.start_trial(
        session_id="s_trans",
        hypothesis_id="h_trans",
        session_budget=10,
        daily_cap=10,
        hypothesis_cap=6,
        region="USA",
        delay=1,
        dataset_category="Fundamental",
    )
    ledger.record_evaluation(
        tid,
        metrics={"sharpe": 0.9},
        is_eligible=False,
        pyramid_tier="draft",
        decision=Decision.STOP_WEAK.value,
        diagnosis="weak",
        region="USA",
        delay=1,
        dataset_category="Fundamental",
    )
    row = ledger.pyramid_coverage(region="USA", delay=1)[0]
    assert row["rejected_count"] == 1
    assert row["passed_count"] == 0

    ledger.record_evaluation(
        tid,
        metrics=_full_passing_metrics(),
        is_eligible=True,
        pyramid_tier="confirmed",
        decision="PROMOTE_CANDIDATE",
        diagnosis="promoted",
        region="USA",
        delay=1,
        dataset_category="Fundamental",
    )
    row2 = ledger.pyramid_coverage(region="USA", delay=1)[0]
    assert row2["passed_count"] == 1
    assert row2["rejected_count"] == 0
    assert row2["confirmed_count"] == 1
    assert row2["draft_count"] == 0


def test_reconcile_pyramid_coverage_backup_and_dry_run(tmp_path: Path) -> None:
    db_path = tmp_path / "trials.sqlite3"
    ledger = TrialLedger(db_path)
    tid = ledger.start_trial(
        session_id="s_rec",
        hypothesis_id="h_rec",
        session_budget=10,
        daily_cap=10,
        hypothesis_cap=6,
        region="CHN",
        delay=1,
        dataset_category="Fundamental",
    )
    ledger.record_evaluation(
        tid,
        metrics=_full_passing_metrics(),
        is_eligible=True,
        pyramid_tier="confirmed",
        decision="PROMOTE",
        diagnosis="ok",
        region="CHN",
        delay=1,
        dataset_category="Fundamental",
    )
    # Corrupt pyramid_coverage manually to simulate historical double-counting
    with ledger._connect() as conn:
        conn.execute("UPDATE pyramid_coverage SET passed_count = 99")
        conn.commit()

    dry = ledger.reconcile_pyramid_coverage(dry_run=True)
    assert dry["dry_run"] is True
    assert dry["backup_path"] is None
    assert ledger.pyramid_coverage(region="CHN")[0]["passed_count"] == 99

    applied = ledger.reconcile_pyramid_coverage(dry_run=False)
    assert applied["backup_path"] is not None
    assert Path(applied["backup_path"]).exists()
    assert ledger.pyramid_coverage(region="CHN")[0]["passed_count"] == 1


def test_same_input_produces_same_decision_across_entry_points(tmp_path: Path) -> None:
    from brainlab.agent_workflow import check_agent_alphas
    from brainlab.config import load_validated_thresholds
    from brainlab.evaluator import evaluate_metrics_offline
    from brainlab.llm import AlphaIdea
    from scripts.wave_runner import evaluate_wave_candidate_live

    cfg, cfg_hash = load_validated_thresholds()
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    client = _mock_passing_alpha_client()

    off = evaluate_metrics_offline(
        metrics=_full_passing_metrics(),
        category_target="Regular",
        thresholds_cfg=cfg,
        config_hash=cfg_hash,
        platform_checks=_full_passing_platform_checks(),
        ledger=ledger,
    )
    wave_out, _ = evaluate_wave_candidate_live(
        client=client,
        alpha_id="ALPHA_PASS",
        idea=AlphaIdea.model_validate(_sample_idea_dict()),
        thresholds_cfg=cfg,
        config_hash=cfg_hash,
        ledger=ledger,
    )
    agent_out = check_agent_alphas(
        ["ALPHA_PASS"],
        brain_client=client,
        category="Regular",
        thresholds=cfg.to_thresholds_dict(),
        pace_seconds=0.0,
        ledger=ledger,
    )[0]
    assert off.decision == wave_out.decision
    assert off.decision.value == agent_out["decision"]
    assert off.is_eligible is wave_out.is_eligible is agent_out["passed"]


def test_multiple_testing_penalty_boundary_below_at_above() -> None:
    from brainlab.decisions import Decision
    from brainlab.evaluator import evaluate_metrics_offline

    # Sharpe 1.65 passes base 1.58, but fails 1.58 + 0.15 = 1.73 once family_trial_count >= 10
    metrics = _full_passing_metrics()
    metrics["sharpe"] = 1.65

    below = evaluate_metrics_offline(
        metrics=metrics,
        platform_checks=_full_passing_platform_checks(),
        family_trial_count=9,
    )
    at_thresh = evaluate_metrics_offline(
        metrics=metrics,
        platform_checks=_full_passing_platform_checks(),
        family_trial_count=10,
    )
    above = evaluate_metrics_offline(
        metrics=metrics,
        platform_checks=_full_passing_platform_checks(),
        family_trial_count=11,
    )

    assert below.decision == Decision.PROMOTE
    assert at_thresh.decision != Decision.PROMOTE
    assert at_thresh.diagnostics.primary_failure_code == "SHARPE"
    assert above.decision != Decision.PROMOTE
    assert above.diagnostics.primary_failure_code == "SHARPE"


def test_api_error_distinguishable_from_weak_hypothesis() -> None:
    from brainlab.decisions import Decision, EvaluationCompleteness
    from brainlab.evaluator import evaluate_metrics_offline

    api_fail = evaluate_metrics_offline(
        metrics={}, api_error=True, error_detail="500 Internal Server Error"
    )
    weak_metrics = _full_passing_metrics()
    weak_metrics["sharpe"] = 0.85
    weak_hyp = evaluate_metrics_offline(
        metrics=weak_metrics, platform_checks=_full_passing_platform_checks()
    )

    assert api_fail.decision == Decision.STOP_ERROR
    assert api_fail.completeness == EvaluationCompleteness.API_ERROR
    assert api_fail.diagnostics.api_error is True
    assert api_fail.diagnostics.primary_failure_code == "API_ERROR"

    assert weak_hyp.decision == Decision.REFINE
    assert weak_hyp.completeness == EvaluationCompleteness.COMPLETE
    assert weak_hyp.diagnostics.api_error is False
    assert weak_hyp.diagnostics.primary_failure_code == "SHARPE"


@pytest.mark.parametrize(
    ("field", "bad_value", "expected_code"),
    [
        ("sharpe", 1.20, "SHARPE"),
        ("fitness", 0.70, "FITNESS"),
        ("turnover", 0.005, "TURNOVER_FLOOR"),
        ("turnover", 0.35, "TURNOVER_CAP"),
        ("margin", 3.0, "MARGIN"),
        ("sub_universe_sharpe", 0.50, "SUB_UNIVERSE_SHARPE"),
        ("max_single_year_pnl_share", 0.55, "SINGLE_YEAR_PNL_SHARE"),
        ("self_correlation", 0.75, "SELF_CORRELATION"),
        ("production_correlation", 0.65, "PRODUCTION_CORRELATION"),
    ],
)
def test_every_mandatory_hard_gate_is_enforced(
    field: str, bad_value: float, expected_code: str
) -> None:
    from brainlab.decisions import Decision
    from brainlab.evaluator import evaluate_metrics_offline

    metrics = _full_passing_metrics()
    metrics[field] = bad_value
    p_checks = _full_passing_platform_checks()
    if field == "sub_universe_sharpe":
        p_checks["sub_universe_sharpe_check"] = False
    outcome = evaluate_metrics_offline(
        metrics=metrics, platform_checks=p_checks
    )
    assert outcome.is_eligible is False
    assert outcome.decision != Decision.PROMOTE
    failed_codes = {g.code for g in outcome.gates if g.hard_gate and g.passed is not True}
    assert expected_code in failed_codes


def test_config_defaults_and_budget_override_guard() -> None:
    from brainlab.config import load_validated_thresholds

    cfg, cfg_hash = load_validated_thresholds()
    assert cfg.search.daily_simulation_cap == 400
    assert cfg.search.max_simulations_per_hypothesis == 6
    assert cfg.search.regular.production_correlation_max == 0.60
    assert cfg.search.global_gates.turnover_hard_cap == 0.30
    assert len(cfg_hash) == 16

    stricter, _ = load_validated_thresholds(prod_corr_max=0.50, turnover_cap=0.25)
    assert stricter.search.regular.production_correlation_max == 0.50
    assert stricter.search.global_gates.turnover_hard_cap == 0.25

    with pytest.raises(ValueError, match="allow_budget_override"):
        load_validated_thresholds(daily_cap=1200)
