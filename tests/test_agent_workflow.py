from __future__ import annotations

import json
from pathlib import Path

from brainlab.agent_workflow import (
    build_agent_brief,
    check_agent_alphas,
    run_agent_candidates,
    validate_agent_candidates,
)
from brainlab.catalog import CatalogSnapshot, CatalogStore
from brainlab.ledger import TrialLedger


class _FakeResponse:
    def __init__(self, status_code=200, payload=None, headers=None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.content = b"{}" if payload is not None else b""

    def json(self):
        return self._payload


class _FakeBrainClient:
    """Minimal mock BRAIN client simulating one multi-sim batch + passing alpha checks."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def request(self, method: str, path: str, **kwargs):
        self.calls.append((method, path))
        if method == "POST" and path == "/simulations":
            body = kwargs.get("json")
            if isinstance(body, list):
                return _FakeResponse(
                    201,
                    {"status": "COMPLETE", "children": ["sim-child-1"]},
                    headers={"Location": "https://api.worldquantbrain.com/simulations/sim-parent"},
                )
            return _FakeResponse(
                201,
                {"status": "COMPLETE", "alpha": "alpha-pass-1"},
                headers={"Location": "https://api.worldquantbrain.com/simulations/sim-single"},
            )
        if method == "GET" and path == "/simulations/sim-child-1":
            return _FakeResponse(200, {"status": "COMPLETE", "alpha": "alpha-pass-1"})
        if method == "GET" and path == "/alphas/alpha-pass-1":
            return _FakeResponse(
                200,
                {
                    "id": "alpha-pass-1",
                    "is": {
                        "sharpe": 1.92,
                        "fitness": 1.28,
                        "turnover": 0.14,
                        "returns": 0.09,
                        "margin": 0.0012,
                        "drawdown": 0.04,
                        "checks": [
                            {"name": "SUB_UNIVERSE_SHARPE", "result": "PASS", "value": 1.48},
                            {"name": "IS_LADDER_SHARPE", "result": "PASS"},
                            {"name": "CONCENTRATED_WEIGHT", "result": "PASS"},
                        ],
                    },
                    "checks": [],
                },
            )
        if method == "GET" and path == "/alphas/alpha-pass-1/check":
            return _FakeResponse(
                200,
                {
                    "is": {
                        "checks": [
                            {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS", "value": 1.48},
                            {"name": "IS_LADDER_SHARPE", "result": "PASS"},
                            {"name": "CONCENTRATED_WEIGHT", "result": "PASS"},
                        ]
                    }
                },
            )
        if method == "GET" and path == "/alphas/alpha-pass-1/correlations/self":
            return _FakeResponse(200, {"schema": {"properties": []}, "records": []})
        if method == "GET" and path == "/alphas/alpha-pass-1/correlations/prod":
            return _FakeResponse(200, {"max": 0.41})
        if method == "GET" and path == "/alphas/alpha-pass-1/recordsets/yearly-stats":
            return _FakeResponse(
                200,
                {
                    "schema": {"properties": [{"name": "year"}, {"name": "pnl"}]},
                    "records": [[2020, 200], [2021, 220], [2022, 180], [2023, 210], [2024, 190]],
                },
            )
        if method == "GET" and path.endswith("/recordsets"):
            return _FakeResponse(200, [])
        return _FakeResponse(404, {})


def _setup_catalog_and_ledger(tmp_path: Path) -> tuple[CatalogStore, TrialLedger]:
    catalog = CatalogStore(tmp_path / "catalog.sqlite3")
    catalog.replace(
        CatalogSnapshot(
            datasets=[
                {
                    "id": "analyst_rev",
                    "name": "Analyst Revisions",
                    "category": {"name": "Analyst"},
                    "subcategory": {"name": "Revisions"},
                }
            ],
            fields=[
                {
                    "id": "anl_up_rev",
                    "dataset": {"id": "analyst_rev"},
                    "category": {"name": "Analyst"},
                    "subcategory": {"name": "Revisions"},
                    "type": "MATRIX",
                    "coverage": 0.92,
                    "description": "Upward analyst revisions",
                    "userCount": 25,
                },
                {
                    "id": "anl_dn_rev",
                    "dataset": {"id": "analyst_rev"},
                    "category": {"name": "Analyst"},
                    "subcategory": {"name": "Revisions"},
                    "type": "MATRIX",
                    "coverage": 0.91,
                    "description": "Downward analyst revisions",
                    "userCount": 25,
                },
            ],
            operators=[
                {"name": "rank", "category": "Cross Sectional", "description": "Rank"},
                {"name": "subtract", "category": "Arithmetic", "description": "Subtract"},
                {"name": "ts_mean", "category": "Time Series", "description": "TS Mean"},
                {"name": "group_neutralize", "category": "Group", "description": "Group Neut"},
            ],
        ),
        min_coverage=0.70,
    )
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    return catalog, ledger


def _sample_candidate(
    expr: str = "group_neutralize(subtract(rank(anl_up_rev), rank(anl_dn_rev)), subindustry)",
) -> dict:
    return {
        "hypothesis": "Net upward analyst revision breadth predicts positive drift over 21 days.",
        "inefficiency": "Analysts anchor to stale estimates and revise gradually.",
        "counterparty": "Investors trading on unrevised consensus headlines.",
        "horizon": "21 trading days",
        "expected_sign": "Positive",
        "failure_conditions": "Fails when macro shock invalidates bottom-up estimates.",
        "falsification_test": (
            "Killed if IS Sharpe < 1.58, turnover >= 0.30, or sub-universe ratio < 0.70."
        ),
        "dataset_category": "Analyst",
        "fields": ["anl_up_rev", "anl_dn_rev"],
        "expression": expr,
        "category_target": "Regular",
        "settings": {
            "instrumentType": "EQUITY",
            "region": "USA",
            "delay": 1,
            "universe": "TOP3000",
            "language": "FASTEXPR",
            "neutralization": "SUBINDUSTRY",
            "truncation": 0.02,
            "decay": 3,
            "pasteurization": "ON",
            "unitHandling": "VERIFY",
            "nanHandling": "ON",
        },
        "why_not_a_clone": "Uses analyst revision breadth rather than price momentum.",
        "known_risks": ["Earnings-season clustering."],
    }


def test_build_agent_brief_and_validate(tmp_path: Path) -> None:
    catalog, ledger = _setup_catalog_and_ledger(tmp_path)
    brief = build_agent_brief(catalog, ledger, region="USA", category="Analyst")
    assert brief["mode"] == "antigravity_single_layer"
    assert brief["dataset_category"] == "Analyst"
    assert len(brief["catalog_fields"]) == 2
    assert len(brief["operators"]) == 4

    validated = validate_agent_candidates(
        [_sample_candidate()],
        catalog=catalog,
        ledger=ledger,
    )
    assert len(validated) == 1
    assert validated[0]["passed"] is True
    assert validated[0]["field_count"] == 2


def test_run_agent_candidates_dry_and_live_passing(tmp_path: Path) -> None:
    catalog, ledger = _setup_catalog_and_ledger(tmp_path)
    dry_summary = run_agent_candidates(
        {"ideas": [_sample_candidate()]},
        catalog=catalog,
        brain_client=None,
        ledger=ledger,
        report_dir=tmp_path / "reports" / "candidates",
        dry_run=True,
    )
    assert dry_summary["candidates_total"] == 1
    assert dry_summary["candidates"][0]["status"] == "DRY_RUN_VALIDATED"
    assert dry_summary["candidates"][0]["idea_source"] == "ANTIGRAVITY_AGENT"

    client = _FakeBrainClient()
    live_summary = run_agent_candidates(
        [_sample_candidate()],
        catalog=catalog,
        brain_client=client,
        ledger=ledger,
        report_dir=tmp_path / "reports" / "candidates",
        dry_run=False,
        batch_size=10,
        use_multi_sim=True,
    )
    assert live_summary["passing_count"] == 1
    cand = live_summary["candidates"][0]
    assert cand["status"] == "PASSING_CANDIDATE"
    assert cand["alpha_id"] == "alpha-pass-1"
    assert cand["submission_status"] == "UNSUBMITTED"
    assert Path(live_summary["report_json"]).exists()
    assert Path(live_summary["run_summary"]).exists()
    data = json.loads(Path(live_summary["report_json"]).read_text(encoding="utf-8"))
    assert data[0]["alpha_id"] == "alpha-pass-1"


def test_check_agent_alphas_and_check_corr_fallback_and_settings(tmp_path: Path) -> None:
    catalog, ledger = _setup_catalog_and_ledger(tmp_path)
    cand = _sample_candidate()
    cand["settings"]["testPeriod"] = "P6Y0M0D"
    cand["settings"]["maxPosition"] = "ON"
    validated = validate_agent_candidates([cand], catalog=catalog, ledger=ledger)
    assert validated[0]["passed"] is True

    class _CheckFallbackClient(_FakeBrainClient):
        def request(self, method: str, path: str, **kwargs):
            if method == "GET" and path in (
                "/alphas/alpha-pass-1/correlations/prod",
                "/alphas/alpha-pass-1/correlations/self",
            ):
                return _FakeResponse(200, {})
            if method == "GET" and path == "/alphas/alpha-pass-1/check":
                return _FakeResponse(
                    200,
                    {
                        "is": {
                            "checks": [
                                {
                                    "name": "LOW_SUB_UNIVERSE_SHARPE",
                                    "result": "PASS",
                                    "value": 1.48,
                                },
                                {"name": "IS_LADDER_SHARPE", "result": "PASS"},
                                {"name": "CONCENTRATED_WEIGHT", "result": "PASS"},
                                {"name": "SELF_CORRELATION", "result": "PASS", "value": 0.44},
                                {"name": "PROD_CORRELATION", "result": "FAIL", "value": 0.8472},
                            ]
                        }
                    },
                )
            return super().request(method, path, **kwargs)

    rows = check_agent_alphas(
        ["alpha-pass-1"],
        brain_client=_CheckFallbackClient(),
        category="Regular",
        pace_seconds=0.0,
    )
    assert len(rows) == 1
    assert rows[0]["metrics"]["self_correlation"] == 0.44
    assert rows[0]["metrics"]["production_correlation"] == 0.8472
    assert rows[0]["passed"] is False
    assert "PRODUCTION_CORRELATION" in rows[0]["failed_gates"]
    assert "PROD_CORRELATION" in rows[0]["live_failures"]


def test_used_field_ids_excludes_structural_conditioning_fields(tmp_path: Path) -> None:
    from brainlab.agent_workflow import _used_field_ids_from_ledger

    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    tid = ledger.start_trial(
        hypothesis_id="h1",
        expression="multiply(rank(custom_signal_a), rank(cap))",
        settings={"region": "ASI", "universe": "MINVOL1M", "delay": 1},
        session_id="s1",
        session_budget=10,
        daily_cap=10,
        hypothesis_cap=6,
    )
    ledger.finish_trial(tid, status="COMPLETED", alpha_id="a1", result={})
    used = _used_field_ids_from_ledger(ledger)
    assert "custom_signal_a" in used
    assert "cap" not in used
