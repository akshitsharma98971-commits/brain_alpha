"""Regression tests reproducing Phase 1/2 audit defects before fixes."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from brainlab.decisions import Decision, EvaluationCompleteness
from brainlab.diagnostics import diagnose_trial
from brainlab.evaluator import evaluate_metrics_offline
from brainlab.ledger import TrialLedger
from brainlab.llm import AlphaIdea, SimulationSettings
from brainlab.simulator import BrainSimulator, SimulationTask


def _sample_idea(category: str = "Regular") -> AlphaIdea:
    return AlphaIdea(
        hypothesis="Post-earnings analyst revision drift persists over 20 trading days.",
        inefficiency="Slow institutional underreaction to analyst estimate revisions.",
        counterparty="Uninformed retail flow and passive benchmark trackers.",
        horizon="1-4 weeks",
        expected_sign="Positive: upward revisions predict positive excess returns.",
        failure_conditions="Fails during macro regime shifts or low analyst coverage.",
        falsification_test="Sharpe < 1.58 or turnover >= 0.30 or ProdCorr >= 0.60.",
        why_not_a_clone="Combines industry-relative revision rank with dispersion scaling.",
        expression="group_rank(ts_delta(anl4_eps_mean, 21), subindustry)",
        fields=["anl4_eps_mean"],
        known_risks=["Macro regime shift"],
        category_target=category,
        settings=SimulationSettings(
            instrumentType="EQUITY",
            region="USA",
            universe="TOP3000",
            delay=1,
            decay=2,
            neutralization="SUBINDUSTRY",
            truncation=0.02,
            language="FASTEXPR",
            pasteurization="ON",
            unitHandling="VERIFY",
            nanHandling="ON",
        ),
    )


def test_repro_3a_performance_failure_not_concealed_by_missing_correlation() -> None:
    """Defect 3A: Sharpe=0.30, Fitness=0.20 must record LOW_SHARPE & LOW_FITNESS with corr=None."""
    outcome = evaluate_metrics_offline(
        metrics={
            "sharpe": 0.30,
            "fitness": 0.20,
            "turnover": 0.15,
            "margin": 8.0,
            "sub_universe_sharpe": 0.25,
            "self_correlation": None,
            "production_correlation": None,
            "max_single_year_pnl_share": None,
        },
        category_target="Regular",
        iteration=1,
    )
    assert outcome.is_eligible is False
    assert outcome.completeness == EvaluationCompleteness.INCOMPLETE_DATA
    # Must have separate economic_decision, infrastructure_status, eligibility_status
    assert hasattr(outcome, "economic_decision")
    assert hasattr(outcome, "infrastructure_status")
    assert hasattr(outcome, "eligibility_status")
    assert outcome.economic_decision == Decision.STOP_WEAK
    codes = set(outcome.diagnostics.taxonomy_failure_codes)
    assert "LOW_SHARPE" in codes
    assert "LOW_FITNESS" in codes


def test_repro_3b_explicit_family_id_with_zero_trials_returns_zero(tmp_path: Path) -> None:
    """Defect 3B: An explicit family_id with 0 trials must return 0, not dataset_category count."""
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    sid = "sess-3b"
    for i in range(12):
        tid = ledger.start_trial(
            session_id=sid,
            hypothesis_id=f"h_{i}",
            session_budget=60,
            daily_cap=400,
            hypothesis_cap=6,
            expression=f"rank(fnd_{i})",
            settings={"region": "USA"},
            region="USA",
            dataset_category="Analyst",
            family_id="fam_existing",
        )
        ledger.finish_trial(tid, status="COMPLETED", alpha_id=f"a_{i}", result={})

    assert ledger.count_family_trials(
        family_id="fam_existing", dataset_category="Analyst", region="USA"
    ) == 12
    assert ledger.count_family_trials(
        family_id="fam_brand_new", dataset_category="Analyst", region="USA"
    ) == 0


def test_repro_3b_simulator_propagates_family_id(tmp_path: Path) -> None:
    """Defect 3B: BrainSimulator.simulate and SimulationTask must propagate family_id."""
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    client = MagicMock()
    resp = MagicMock()
    resp.headers = {"Location": "/simulations/sim_1"}
    resp.content = b""
    client.request.side_effect = [
        resp,
        MagicMock(
            status_code=200,
            headers={},
            content=b'{"status": "COMPLETE", "alpha": "alpha_1"}',
            json=lambda: {"status": "COMPLETE", "alpha": "alpha_1"},
        ),
    ]
    sim = BrainSimulator(client, ledger=ledger, stop_file=tmp_path / "STOP")
    idea = _sample_idea()
    res = sim.simulate(
        idea,
        hypothesis_id="h_fam",
        session_id="s_fam",
        session_budget=60,
        daily_cap=400,
        family_id="fam_alpha_1",
    )
    row = ledger.recent_trials(limit=1)[0]
    assert res["trial_id"] == row["trial_id"]
    assert row["family_id"] == "fam_alpha_1"

    task = SimulationTask(
        candidate_index=0,
        idea=idea,
        hypothesis_id="h_fam_2",
        family_id="fam_alpha_2",
    )
    assert task.family_id == "fam_alpha_2"


def test_repro_3c_production_correlation_triggers_stop_corr() -> None:
    """Defect 3C: PRODUCTION_CORRELATION failure must trigger Decision.STOP_CORR."""
    outcome = evaluate_metrics_offline(
        metrics={
            "sharpe": 2.10,
            "fitness": 1.30,
            "turnover": 0.12,
            "margin": 10.0,
            "sub_universe_sharpe": 1.80,
            "self_correlation": 0.30,
            "production_correlation": 0.65,
            "max_single_year_pnl_share": 0.25,
        },
        category_target="Regular",
        platform_checks={
            "sub_universe_sharpe_check": True,
            "is_ladder_check": True,
            "concentrated_weight_check": True,
        },
        iteration=1,
    )
    assert outcome.decision == Decision.STOP_CORR
    assert outcome.is_eligible is False


def test_repro_3c_powerpool_platform_check_maps_correctly() -> None:
    """Defect 3C: POWER_POOL_CORRELATION platform check must map to SELF_CORRELATION gate."""
    outcome = evaluate_metrics_offline(
        metrics={
            "sharpe": 1.50,
            "fitness": 1.10,
            "turnover": 0.15,
            "margin": 8.0,
            "sub_universe_sharpe": 1.20,
            "self_correlation": None,
            "production_correlation": None,
            "max_single_year_pnl_share": 0.25,
        },
        category_target="PowerPool",
        platform_checks=[{"name": "POWER_POOL_CORRELATION", "result": "FAIL"}],
        iteration=1,
    )
    assert outcome.decision == Decision.STOP_CORR
    assert outcome.is_eligible is False


def test_repro_3d_diagnostics_uses_thresholds_yaml_defaults() -> None:
    """Defect 3D: diagnose_trial must use thresholds.yaml defaults (0.60, not 0.70/0.65)."""
    idea = _sample_idea("Regular")
    diag = diagnose_trial(
        idea,
        metrics={
            "sharpe": 2.0,
            "fitness": 1.2,
            "turnover": 0.15,
            "margin": 8.0,
            "self_correlation": 0.62,  # >= 0.60 in thresholds.yaml, but < 0.70 old hardcoded!
            "production_correlation": 0.30,
            "max_single_year_pnl_share": 0.25,
        },
        thresholds=None,
    )
    assert diag.action == "STOP_CORR"


def test_repro_3f_dsr_not_fabricated_from_annual_summary() -> None:
    """Defect 3F: Annual summary rows alone must not fabricate exact DSR without daily returns."""
    outcome = evaluate_metrics_offline(
        metrics={
            "sharpe": 2.0,
            "fitness": 1.3,
            "turnover": 0.15,
            "margin": 8.0,
            "sub_universe_sharpe": 1.6,
            "self_correlation": 0.30,
            "production_correlation": 0.30,
            "max_single_year_pnl_share": 0.25,
        },
        category_target="Regular",
        yearly_records=[{"year": 2022, "pnl": 100.0}, {"year": 2023, "pnl": 110.0}],
    )
    # Exact DSR must be None (INSUFFICIENT_DATA) when daily return series is unavailable.
    assert outcome.diagnostics.deflated_sharpe_ratio is None


def test_repro_3g_simulator_classifies_http_429_rate_limit(tmp_path: Path) -> None:
    """Defect 3G: Simulator must classify HTTP 429 as RATE_LIMIT rather than generic FAILED."""
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    client = MagicMock()
    resp = requests.Response()
    resp.status_code = 429
    resp._content = json.dumps({"detail": "Rate limit exceeded"}).encode("utf-8")
    exc = requests.HTTPError("429 Too Many Requests", response=resp)
    client.request.side_effect = exc

    sim = BrainSimulator(client, ledger=ledger, stop_file=tmp_path / "STOP")
    with pytest.raises(requests.HTTPError):
        sim.simulate(
            _sample_idea(),
            hypothesis_id="h_429",
            session_id="s_429",
            session_budget=60,
            daily_cap=400,
        )
    row = ledger.recent_trials(limit=1)[0]
    assert row["failure_category"] == "RATE_LIMIT"
