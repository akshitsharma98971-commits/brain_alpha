import base64
import json
import sqlite3

import pytest
import requests

from brainlab.auth import AuthenticationError, authenticate
from brainlab.catalog import CatalogSnapshot, CatalogStore
from brainlab.client import BrainClient
from brainlab.config import Settings
from brainlab.diagnostics import apply_deterministic_refinement, diagnose_trial
from brainlab.ledger import TrialLedger
from brainlab.llm import AlphaIdea, CatalogField, CatalogOperator, SanitizedResearchContext
from brainlab.pyramid import find_pyramid_gaps
from brainlab.research import ResearchRunner
from brainlab.simulator import BrainSimulator, SimulationTask
from brainlab.validation import (
    auto_repair_idea,
    evaluate_gates,
    load_thresholds,
    validate_idea,
)


def _idea(
    *,
    fields=None,
    expression="rank(mat_field)",
    decay=1,
    neutralization="SECTOR",
    dataset_category="Fundamental",
):
    return AlphaIdea.model_validate(
        {
            "hypothesis": "Firms with strong cash conversion outperform accrual-heavy peers.",
            "inefficiency": "Market underreacts to cash flow backing.",
            "counterparty": "Headline EPS momentum traders.",
            "horizon": "1-3 months",
            "expected_sign": "Positive",
            "failure_conditions": "Fails if turnover > 0.30 or Sharpe < 1.0.",
            "falsification_test": "Stop if baseline Sharpe < 0.85.",
            "dataset_category": dataset_category,
            "fields": fields or ["mat_field"],
            "expression": expression,
            "category_target": "Regular",
            "settings": {
                "instrumentType": "EQUITY",
                "region": "USA",
                "delay": 1,
                "universe": "TOP3000",
                "language": "FASTEXPR",
                "neutralization": neutralization,
                "truncation": 0.02,
                "decay": decay,
                "pasteurization": "ON",
                "unitHandling": "VERIFY",
                "nanHandling": "ON",
            },
            "why_not_a_clone": "Distinct cash conversion mechanism.",
            "known_risks": ["Quarter-end seasonality."],
        }
    )


def _rich_context():
    return SanitizedResearchContext(
        theme="cash conversion",
        catalog_fields=[
            CatalogField(
                id="mat_field",
                dataset="ds1",
                category="Fundamental",
                subcategory="quality",
                type="MATRIX",
                coverage=0.92,
                description="Cash flow quality",
            ),
            CatalogField(
                id="mat_field_2",
                dataset="ds2",
                category="Analyst",
                subcategory="revisions",
                type="MATRIX",
                coverage=0.90,
                description="Revision momentum",
            ),
            CatalogField(
                id="vec_field",
                dataset="ds3",
                category="News",
                subcategory="sentiment",
                type="VECTOR",
                coverage=0.88,
                description="News vector sentiment",
            ),
        ],
        operator_catalog=[
            CatalogOperator(name="rank", description="Cross-sectional rank"),
            CatalogOperator(name="vec_avg", description="Vector average"),
            CatalogOperator(name="subtract", description="Subtract"),
            CatalogOperator(name="group_neutralize", description="Group neutralize"),
            CatalogOperator(name="ts_mean", description="TS mean"),
            CatalogOperator(name="multiply", description="Multiply"),
        ],
        used_field_ids=[],
    )


def test_validator_catches_vector_matrix_unit_and_group_errors():
    ctx = _rich_context()
    th = load_thresholds()

    res_vec = validate_idea(_idea(fields=["vec_field"], expression="rank(vec_field)"), ctx, th)
    assert "VECTOR_NEEDS_REDUCER" in {i.code for i in res_vec.issues}

    res_mat = validate_idea(
        _idea(fields=["mat_field"], expression="rank(vec_avg(mat_field))"), ctx, th
    )
    assert "VECTOR_OP_ON_MATRIX" in {i.code for i in res_mat.issues}

    res_unit = validate_idea(
        _idea(fields=["mat_field", "mat_field_2"], expression="subtract(mat_field, mat_field_2)"),
        ctx,
        th,
    )
    assert "UNNORMALIZED_BINARY_OP" in {i.code for i in res_unit.issues}

    res_grp = validate_idea(
        _idea(fields=["mat_field"], expression="group_neutralize(rank(mat_field), bad_group)"),
        ctx,
        th,
    )
    assert "INVALID_GROUP_ARG" in {i.code for i in res_grp.issues}

    expr_ok = "group_neutralize(subtract(rank(vec_avg(vec_field)), rank(mat_field)), subindustry)"
    res_ok = validate_idea(
        _idea(fields=["vec_field", "mat_field"], expression=expr_ok),
        ctx,
        th,
    )
    assert res_ok.passed, res_ok.issues


def test_pyramid_gap_prioritizes_untested_high_coverage_categories(tmp_path):
    store = CatalogStore(tmp_path / "catalog.sqlite3")
    store.replace(
        CatalogSnapshot(
            datasets=[
                {"id": "ds_f", "name": "Fund", "category": "Fundamental"},
                {"id": "ds_a", "name": "Analyst", "category": "Analyst"},
            ],
            fields=[
                {
                    "id": "f1",
                    "dataset_id": "ds_f",
                    "category": "Fundamental",
                    "type": "MATRIX",
                    "coverage": 0.95,
                    "usage_count": 50,
                },
                {
                    "id": "a1",
                    "dataset_id": "ds_a",
                    "category": "Analyst",
                    "type": "MATRIX",
                    "coverage": 0.95,
                    "usage_count": 2,
                },
                {
                    "id": "a2",
                    "dataset_id": "ds_a",
                    "category": "Analyst",
                    "type": "MATRIX",
                    "coverage": 0.92,
                    "usage_count": 1,
                },
            ],
            operators=[{"name": "rank", "description": "Rank"}],
        ),
        min_coverage=0.70,
    )
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    tid = ledger.start_trial(
        session_id="s1",
        hypothesis_id="h1",
        session_budget=10,
        daily_cap=400,
        hypothesis_cap=3,
        dataset_category="Fundamental",
    )
    ledger.record_evaluation(
        tid,
        metrics={"sharpe": 1.8},
        is_eligible=True,
        pyramid_tier="confirmed",
        decision="PROMOTE",
        diagnosis="Passed",
        region="USA",
        delay=1,
        dataset_category="Fundamental",
    )

    gaps = find_pyramid_gaps(store, ledger, region="USA", delay=1)
    assert gaps[0].dataset_category == "Analyst"
    assert gaps[0].confirmed_count == 0
    assert gaps[1].dataset_category == "Fundamental"
    assert gaps[1].confirmed_count == 1


def test_ledger_migrates_legacy_db_and_writes_sanitized_artifacts(tmp_path):
    db_path = tmp_path / "trials.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """CREATE TABLE simulation_trials (
            trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            local_day TEXT NOT NULL,
            hypothesis_id TEXT NOT NULL,
            alpha_id TEXT,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            result_json TEXT
        )"""
    )
    conn.commit()
    conn.close()

    ledger = TrialLedger(db_path)
    ledger.upsert_hypothesis(
        hypothesis_id="h-legacy",
        theme="quality",
        dataset_category="Fundamental",
        hypothesis="Cash conversion predicts returns.",
        falsification_test="Sharpe < 0.85",
    )
    tid = ledger.start_trial(
        session_id="s-mig",
        hypothesis_id="h-legacy",
        session_budget=400,
        daily_cap=400,
        hypothesis_cap=3,
        expression="rank(f1)",
        dataset_category="Fundamental",
    )
    ledger.finish_trial(tid, status="COMPLETED", alpha_id="alpha-mig", result={"ok": True})
    ledger.record_evaluation(
        tid,
        metrics={"sharpe": 1.9, "fitness": 1.3, "turnover": 0.15, "margin": 18.0},
        is_eligible=True,
        pyramid_tier="confirmed",
        decision="PROMOTE",
        diagnosis="Passed all checks",
        dataset_category="Fundamental",
    )

    artifacts = ledger.write_ledger_artifacts(tmp_path / "ledger")
    assert artifacts["summary_json"].exists()
    assert "alpha-mig" in artifacts["summary_json"].read_text(encoding="utf-8")
    assert "Fundamental" in artifacts["pyramid_md"].read_text(encoding="utf-8")
    assert "Cash conversion" in artifacts["hypotheses_md"].read_text(encoding="utf-8")


def test_diagnostics_enforces_single_change_and_stops_weak_or_correlated():
    th = load_thresholds()
    idea = _idea(decay=1)

    d_unit = diagnose_trial(
        idea, error_detail='Incompatible unit for input of "subtract"', thresholds=th
    )
    assert d_unit.action == "FIX_UNIT_OR_TYPE"

    d_corr = diagnose_trial(
        idea,
        metrics={"sharpe": 2.1, "self_correlation": 0.75, "production_correlation": 0.3},
        gates=evaluate_gates(
            {"sharpe": 2.1, "self_correlation": 0.75, "production_correlation": 0.3},
            "Regular",
            th,
        ),
        thresholds=th,
    )
    assert d_corr.action == "STOP_CORR"

    d_weak = diagnose_trial(
        idea,
        metrics={"sharpe": 0.4, "turnover": 0.12},
        gates=evaluate_gates({"sharpe": 0.4, "turnover": 0.12}, "Regular", th),
        thresholds=th,
    )
    assert d_weak.action == "STOP_WEAK"

    d_tvr = diagnose_trial(
        idea,
        metrics={"sharpe": 1.7, "fitness": 1.1, "turnover": 0.35, "margin": 16.0},
        gates=evaluate_gates(
            {"sharpe": 1.7, "fitness": 1.1, "turnover": 0.35, "margin": 16.0},
            "Regular",
            th,
            platform_checks={
                "sub_universe_sharpe_check": True,
                "is_ladder_check": True,
                "concentrated_weight_check": True,
            },
        ),
        thresholds=th,
    )
    assert d_tvr.action == "REFINE_ONE_SETTING"
    refined = apply_deterministic_refinement(idea, d_tvr)
    assert refined is not None
    assert refined.settings.decay == 3
    assert refined.expression == idea.expression


def test_multi_sim_batch_and_recovery_support_high_throughput(tmp_path):
    class FakeResp:
        def __init__(self, payload=None, status=200, headers=None):
            self.payload = payload or {}
            self.status_code = status
            self.headers = headers or {}
            self.content = json.dumps(self.payload).encode()

        def json(self):
            return self.payload

    class MultiSimClient:
        def __init__(self):
            self.post_lengths = []

        def request(self, method, path, **kwargs):
            if method == "POST" and path == "/simulations":
                body = kwargs["json"]
                assert isinstance(body, list)
                self.post_lengths.append(len(body))
                return FakeResp(
                    status=201,
                    headers={"Location": "/simulations/batch-1", "Retry-After": "0"},
                )
            if path == "/simulations/batch-1":
                return FakeResp(
                    {"status": "COMPLETE", "children": ["child-1", "child-2", "child-3"]}
                )
            if path.startswith("/simulations/child-"):
                cid = path.rsplit("-", 1)[-1]
                return FakeResp({"status": "COMPLETE", "alpha": f"alpha-{cid}"})
            if path == "/simulations/pending-99":
                return FakeResp({"status": "COMPLETE", "alpha": "alpha-recovered"})
            raise AssertionError(f"Unexpected {method} {path}")

    client = MultiSimClient()
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    sim = BrainSimulator(
        client, ledger=ledger, stop_file=tmp_path / "STOP", sleep_fn=lambda _: None
    )
    tasks = [
        SimulationTask(
            idea=_idea(fields=[f"f{i}"], expression=f"rank(f{i})"),
            hypothesis_id=f"h{i}",
            candidate_index=i,
        )
        for i in range(3)
    ]
    results = sim.simulate_batch(
        tasks,
        session_id="s-batch",
        session_budget=400,
        daily_cap=400,
        batch_size=10,
        concurrency=2,
    )
    assert client.post_lengths == [3]
    assert [r["alpha_id"] for r in results] == ["alpha-1", "alpha-2", "alpha-3"]

    # Test recovery of an interrupted IN_PROGRESS trial
    pending_tid = ledger.start_trial(
        session_id="s-rec",
        hypothesis_id="h-rec",
        session_budget=400,
        daily_cap=400,
        hypothesis_cap=3,
    )
    ledger.record_simulation_id(pending_tid, "pending-99")
    recovered = sim.recover_pending()
    assert recovered == [
        {"trial_id": pending_tid, "alpha_id": "alpha-recovered", "status": "COMPLETED"}
    ]


def test_non_interactive_auth_and_base64_cookie_secret():
    settings = Settings(
        email="u@example.com",
        password="pw",  # pragma: allowlist secret
        non_interactive=True,
    )
    session = requests.Session()
    challenge = requests.Response()
    challenge.status_code = 401
    challenge.url = f"{settings.base_url}/authentication"
    challenge.headers["Location"] = "/authentication/persona?token=secret"
    challenge._content = b'{"message":"persona"}'
    session.post = lambda *args, **kwargs: challenge

    with pytest.raises(AuthenticationError, match="BRAIN_SESSION_COOKIES"):
        authenticate(session, settings)

    raw_cookies = json.dumps(
        {
            "base_url": "https://api.worldquantbrain.com",
            "cookies": [{"name": "t", "value": "ci-cookie", "domain": "api.worldquantbrain.com"}],
        }
    )
    b64 = base64.b64encode(raw_cookies.encode("utf-8")).decode("ascii")
    ci_settings = Settings(
        email="cookie-session",
        password="cookie-session",  # pragma: allowlist secret
        session_cookies_b64_or_json=b64,
    )
    client = BrainClient(ci_settings, cookie_path=None)
    assert client._authenticated is True
    assert client.session.cookies.get("t") == "ci-cookie"


def test_closed_loop_research_diagnoses_high_turnover_and_promotes_refinement(tmp_path):
    store = CatalogStore(tmp_path / "catalog.sqlite3")
    store.replace(
        CatalogSnapshot(
            datasets=[{"id": "ds_a", "name": "Analyst", "category": "Analyst"}],
            fields=[
                {
                    "id": "anl_rev",
                    "dataset_id": "ds_a",
                    "category": "Analyst",
                    "subcategory": "rev",
                    "type": "MATRIX",
                    "coverage": 0.95,
                }
            ],
            operators=[{"name": "rank", "description": "Rank"}],
        ),
        min_coverage=0.70,
    )

    class FakeResp:
        def __init__(self, payload=None, status=200, headers=None):
            self.payload = payload or {}
            self.status_code = status
            self.headers = headers or {}
            self.content = json.dumps(self.payload).encode()

        def json(self):
            return self.payload

    class LoopClient:
        def __init__(self):
            self.sims = []

        def request(self, method, path, **kwargs):
            if method == "POST" and path == "/simulations":
                self.sims.append(kwargs["json"])
                idx = len(self.sims)
                return FakeResp(
                    status=201, headers={"Location": f"/simulations/{idx}", "Retry-After": "0"}
                )
            if path.startswith("/simulations/"):
                idx = path.rsplit("/", 1)[-1]
                return FakeResp({"status": "COMPLETE", "alpha": f"alpha-{idx}"})
            if path.endswith("/check"):
                return FakeResp(
                    {
                        "is": {
                            "checks": [
                                {"name": "CONCENTRATED_WEIGHT", "result": "PASS"},
                                {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS", "value": 1.4},
                                {"name": "IS_LADDER_SHARPE", "result": "PASS"},
                            ]
                        }
                    }
                )
            if path.endswith("/correlations/self"):
                return FakeResp({"correlation": 0.2})
            if path.endswith("/correlations/prod"):
                return FakeResp({"max": 0.3})
            if path.endswith("/recordsets/yearly-stats"):
                return FakeResp(
                    {
                        "records": [
                            {"year": 2021, "pnl": 100.0},
                            {"year": 2022, "pnl": 100.0},
                            {"year": 2023, "pnl": 100.0},
                        ]
                    }
                )
            if path == "/alphas/alpha-1":
                return FakeResp(
                    {
                        "id": "alpha-1",
                        "is": {"sharpe": 1.75, "fitness": 1.15, "turnover": 0.34, "margin": 0.0016},
                    }
                )
            if path == "/alphas/alpha-2":
                return FakeResp(
                    {
                        "id": "alpha-2",
                        "is": {"sharpe": 1.82, "fitness": 1.25, "turnover": 0.20, "margin": 0.0018},
                    }
                )
            raise AssertionError(f"Unexpected path {path}")

    client = LoopClient()
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    sim = BrainSimulator(
        client, ledger=ledger, stop_file=tmp_path / "STOP", sleep_fn=lambda _: None
    )
    runner = ResearchRunner(
        catalog=store,
        generator=lambda _: _idea(
            fields=["anl_rev"], expression="rank(anl_rev)", decay=1, dataset_category="Analyst"
        ),
        simulator=sim,
        brain_client=client,
        report_dir=tmp_path / "reports" / "candidates",
    )

    rows = runner.run(
        "",
        session_id="closed-loop-test",
        session_budget=5,
        daily_cap=400,
        auto_gap=True,
        stop_on_first_pass=True,
    )
    assert len(client.sims) == 2
    assert client.sims[0]["settings"]["decay"] == 1
    assert client.sims[1]["settings"]["decay"] == 3
    assert rows[0]["status"] == "PASSING_CANDIDATE"
    assert rows[0]["alpha_id"] == "alpha-2"
    assert (tmp_path / "reports" / "runs" / "run-closed-loop-test.md").exists()
    assert (tmp_path / "reports" / "ledger" / "pyramid_coverage.md").exists()


def test_auto_repair_fixes_type_unit_and_group_errors():
    ctx = _rich_context()
    th = load_thresholds()

    bad_vec = _idea(fields=["vec_field"], expression="rank(vec_field)")
    fixed_vec = auto_repair_idea(bad_vec, ctx, th)
    assert fixed_vec is not None
    assert fixed_vec.expression == "rank(vec_avg(vec_field))"

    bad_mat = _idea(fields=["mat_field"], expression="rank(vec_avg(mat_field))")
    fixed_mat = auto_repair_idea(bad_mat, ctx, th)
    assert fixed_mat is not None
    assert fixed_mat.expression == "rank(mat_field)"

    bad_unit = _idea(
        fields=["mat_field", "mat_field_2"],
        expression="subtract(mat_field, mat_field_2)",
    )
    fixed_unit = auto_repair_idea(bad_unit, ctx, th)
    assert fixed_unit is not None
    assert fixed_unit.expression == "subtract(rank(mat_field), rank(mat_field_2))"

    bad_grp = _idea(
        fields=["mat_field"],
        expression="group_neutralize(rank(mat_field), invalid_grp)",
    )
    fixed_grp = auto_repair_idea(bad_grp, ctx, th)
    assert fixed_grp is not None
    assert fixed_grp.expression == "group_neutralize(rank(mat_field), subindustry)"


def test_research_simulates_auto_repaired_ideas_and_targets_multiple_alphas(tmp_path):
    store = CatalogStore(tmp_path / "catalog.sqlite3")
    store.replace(
        CatalogSnapshot(
            datasets=[
                {"id": "ds_a", "name": "Analyst", "category": "Analyst"},
                {"id": "ds_f", "name": "Fundamental", "category": "Fundamental"},
            ],
            fields=[
                {
                    "id": f"f_{i}",
                    "dataset_id": "ds_a" if i < 3 else "ds_f",
                    "category": "Analyst" if i < 3 else "Fundamental",
                    "subcategory": "rev",
                    "type": "VECTOR" if i == 0 else "MATRIX",
                    "coverage": 0.95,
                }
                for i in range(6)
            ],
            operators=[
                {"name": "rank", "description": "Rank"},
                {"name": "vec_avg", "description": "Vector avg"},
            ],
        ),
        min_coverage=0.70,
    )

    class FakeResp:
        def __init__(self, payload=None, status=200, headers=None):
            self.payload = payload or {}
            self.status_code = status
            self.headers = headers or {}
            self.content = json.dumps(self.payload).encode()

        def json(self):
            return self.payload

    class MultiTargetClient:
        def __init__(self):
            self.sims = []

        def request(self, method, path, **kwargs):
            if method == "POST" and path == "/simulations":
                body = kwargs["json"]
                items = body if isinstance(body, list) else [body]
                start = len(self.sims)
                self.sims.extend(items)
                if isinstance(body, list):
                    return FakeResp(
                        status=201,
                        headers={
                            "Location": f"/simulations/batch-{start}",
                            "Retry-After": "0",
                        },
                    )
                return FakeResp(
                    status=201,
                    headers={"Location": f"/simulations/single-{start}", "Retry-After": "0"},
                )
            if path.startswith("/simulations/batch-"):
                start = int(path.rsplit("-", 1)[-1])
                return FakeResp(
                    {
                        "status": "COMPLETE",
                        "children": [f"child-{start + idx}" for idx in range(3)],
                    }
                )
            if path.startswith("/simulations/child-") or path.startswith("/simulations/single-"):
                idx = path.rsplit("-", 1)[-1]
                return FakeResp({"status": "COMPLETE", "alpha": f"alpha-{idx}"})
            if path.endswith("/check"):
                return FakeResp(
                    {
                        "is": {
                            "checks": [
                                {"name": "CONCENTRATED_WEIGHT", "result": "PASS"},
                                {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS", "value": 1.4},
                                {"name": "IS_LADDER_SHARPE", "result": "PASS"},
                            ]
                        }
                    }
                )
            if path.endswith("/correlations/self"):
                return FakeResp({"correlation": 0.2})
            if path.endswith("/correlations/prod"):
                return FakeResp({"max": 0.3})
            if path.endswith("/recordsets/yearly-stats"):
                return FakeResp(
                    {
                        "records": [
                            {"year": 2021, "pnl": 100.0},
                            {"year": 2022, "pnl": 100.0},
                            {"year": 2023, "pnl": 100.0},
                        ]
                    }
                )
            if path.startswith("/alphas/"):
                return FakeResp(
                    {
                        "id": path.rsplit("/", 1)[-1],
                        "is": {"sharpe": 1.85, "fitness": 1.25, "turnover": 0.18, "margin": 0.0017},
                    }
                )
            raise AssertionError(f"Unexpected path {path}")

    client = MultiTargetClient()
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    sim = BrainSimulator(
        client, ledger=ledger, stop_file=tmp_path / "STOP", sleep_fn=lambda _: None
    )

    def batch_gen(ctx, count):
        unused = [f for f in ctx.catalog_fields if f.field_id not in ctx.used_field_ids]
        ideas = []
        for f in unused[:count]:
            # Deliberately omit vec_avg for VECTOR field f_0 so auto-repair rescues it!
            ideas.append(
                _idea(
                    fields=[f.field_id],
                    expression=f"rank({f.field_id})",
                    dataset_category=f.category,
                )
            )
        return ideas

    runner = ResearchRunner(
        catalog=store,
        generator=lambda ctx: batch_gen(ctx, 1)[0],
        batch_generator=batch_gen,
        simulator=sim,
        brain_client=client,
        report_dir=tmp_path / "reports" / "candidates",
    )

    rows = runner.run(
        "",
        session_id="multi-alpha-target",
        session_budget=10,
        daily_cap=400,
        stop_on_first_pass=False,
        target_finalists=3,
        batch_size=3,
        concurrency=2,
        auto_gap=True,
    )
    winners = [r for r in rows if r["status"] == "PASSING_CANDIDATE"]
    assert len(winners) == 3
    assert "rank(vec_avg(f_0))" in [s["regular"] for s in client.sims]
    assert len(list((tmp_path / "reports" / "candidates").glob("candidate-*.md"))) == 3


def test_checker_selects_second_api_or_distinct_model(tmp_path, monkeypatch):
    from brainlab.config import load_checker_model, load_checker_provider

    for var in (
        "LLM_PROVIDER",
        "CHECKER_LLM_PROVIDER",
        "CHECKER_MODEL",
        "GROQ_API_KEY",
        "GRAQ_API_KEY",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("GRAQ_API_KEY=g1\nGEMINI_API_KEY=m1\n", encoding="utf-8")
    assert load_checker_provider(env_file) == "gemini"

    env_groq_only = tmp_path / ".env.groq"
    env_groq_only.write_text("GRAQ_API_KEY=g1\n", encoding="utf-8")
    assert load_checker_provider(env_groq_only) == "groq"
    assert load_checker_model("groq", env_groq_only) == "llama-3.3-70b-versatile"


def test_checker_multi_round_refinement_and_no_prod_corr_gaming(tmp_path):
    from brainlab.checker import AlphaChecker

    th = load_thresholds()
    ctx = _rich_context()
    checker_calls = []

    def fake_checker_ai(c, idea, diag_text):
        checker_calls.append(diag_text)
        data = idea.model_dump(by_alias=True)
        data["expression"] = f"group_neutralize({idea.expression}, subindustry)"
        return AlphaIdea.model_validate(data)

    checker = AlphaChecker(checker_refiner=fake_checker_ai, thresholds=th)

    # 1. Production correlation >= 0.65 must immediately return NOT_FEASIBLE without calling AI.
    high_corr_metrics = {
        "sharpe": 2.1,
        "fitness": 1.3,
        "turnover": 0.15,
        "margin": 8.0,
        "self_correlation": 0.3,
        "production_correlation": 0.65,
    }
    gates_corr = evaluate_gates(high_corr_metrics, "Regular", th)
    d_corr = checker.evaluate_and_decide(
        idea=_idea(), context=ctx, metrics=high_corr_metrics, gates=gates_corr
    )
    assert d_corr.verdict == "NOT_FEASIBLE"
    assert not checker_calls

    # 2. PowerPool skips ProdCorr check and accepts Sharpe >= 1.0, SelfCorr < 0.50, Margin >= 5.
    pp_idea = _idea().model_copy(update={"category_target": "PowerPool"})
    pp_metrics = {
        "sharpe": 1.15,
        "turnover": 0.18,
        "margin": 5.2,
        "self_correlation": 0.40,
        "max_single_year_pnl_share": 0.30,
    }
    pp_gates = evaluate_gates(
        pp_metrics,
        "PowerPool",
        th,
        platform_checks={
            "sub_universe_sharpe_check": True,
            "concentrated_weight_check": True,
        },
    )
    d_pp = checker.evaluate_and_decide(
        idea=pp_idea, context=ctx, metrics=pp_metrics, gates=pp_gates
    )
    assert d_pp.verdict == "SUBMITTABLE_EXCELLENT"

    # 3. Inverted Sharpe + extreme turnover refines in 1 step (negate + smooth + decay=5).
    inv_metrics = {
        "sharpe": -1.82,
        "fitness": -0.55,
        "turnover": 1.09,
        "margin": -1.86,
        "max_single_year_pnl_share": 0.30,
    }
    inv_gates = evaluate_gates(inv_metrics, "Regular", th)
    d_inv = checker.evaluate_and_decide(
        idea=_idea(decay=1), context=ctx, metrics=inv_metrics, gates=inv_gates, iteration=1
    )
    assert d_inv.verdict == "REFINE"
    assert d_inv.refined_idea is not None
    assert d_inv.refined_idea.settings.decay == 5
    assert "multiply(-1, ts_mean(" in d_inv.refined_idea.expression

    # 4. Viable Sharpe=1.25 failing Sharpe gate invokes Checker AI refiner.
    low_s_metrics = {
        "sharpe": 1.25,
        "fitness": 0.85,
        "turnover": 0.18,
        "margin": 6.0,
        "self_correlation": 0.2,
        "production_correlation": 0.4,
        "max_single_year_pnl_share": 0.3,
    }
    low_s_gates = evaluate_gates(
        low_s_metrics,
        "Regular",
        th,
        platform_checks={
            "sub_universe_sharpe_check": True,
            "is_ladder_check": True,
            "concentrated_weight_check": True,
        },
    )
    d_ref = checker.evaluate_and_decide(
        idea=_idea(), context=ctx, metrics=low_s_metrics, gates=low_s_gates, iteration=2
    )
    assert d_ref.verdict == "REFINE"
    assert len(checker_calls) == 1
    assert d_ref.refined_idea is not None
    assert "group_neutralize(" in d_ref.refined_idea.expression


def test_region_agnostic_and_super_alpha_multi_simulations(tmp_path):
    class FakeResp:
        def __init__(self, payload=None, status=200, headers=None):
            self.payload = payload or {}
            self.status_code = status
            self.headers = headers or {}
            self.content = json.dumps(self.payload).encode()

        def json(self):
            return self.payload

    class MultiFeatureClient:
        def __init__(self):
            self.posts = []

        def request(self, method, path, **kwargs):
            if method == "POST" and path == "/simulations":
                body = kwargs["json"]
                self.posts.append(body)
                if body["type"] == "REGION_AGNOSTIC":
                    return FakeResp(
                        status=201,
                        headers={"Location": "/simulations/ra-1", "Retry-After": "0"},
                    )
                if body["type"] == "SUPER":
                    return FakeResp(
                        status=201,
                        headers={"Location": "/simulations/sup-1", "Retry-After": "0"},
                    )
            if path == "/simulations/ra-1":
                return FakeResp(
                    {
                        "status": "COMPLETE",
                        "ra_children": [
                            {"region": "USA", "universe": "LARGE", "alpha_id": "a-usa"},
                            {"region": "EUR", "universe": "LARGE", "alpha_id": "a-eur"},
                        ],
                    }
                )
            if path == "/simulations/sup-1":
                return FakeResp({"status": "COMPLETE", "alpha": "super-alpha-1"})
            raise AssertionError(f"Unexpected {method} {path}")

    client = MultiFeatureClient()
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    sim = BrainSimulator(
        client, ledger=ledger, stop_file=tmp_path / "STOP", sleep_fn=lambda _: None
    )

    ra = sim.simulate_region_agnostic(_idea(), universe="LARGE")
    assert client.posts[0]["type"] == "REGION_AGNOSTIC"
    assert client.posts[0]["region"] == "ALL"
    assert len(ra["children"]) == 2
    assert ra["children"][1]["alpha_id"] == "a-eur"

    sup = sim.simulate_super_alpha(selection="sharpe > 1.58", combo="1", region="USA")
    assert client.posts[1]["type"] == "SUPER"
    assert client.posts[1]["selection"] == "sharpe > 1.58"
    assert sup["alpha_id"] == "super-alpha-1"


def test_principles_engine_pairs_fields_and_injects_book_guidance(tmp_path):
    from brainlab.principles import get_principles_prompt, prioritize_complementary_fields
    from brainlab.research import build_context

    prompt = get_principles_prompt("Analyst")
    assert "Grinold & Kahn" in prompt
    assert "group_neutralize" in prompt

    store = CatalogStore(tmp_path / "catalog.sqlite3")
    store.replace(
        CatalogSnapshot(
            datasets=[{"id": "ds_anl", "name": "Analyst", "category": "Analyst"}],
            fields=[
                {
                    "id": "anl_misc_a",
                    "dataset_id": "ds_anl",
                    "category": "Analyst",
                    "type": "MATRIX",
                    "coverage": 0.99,
                },
                {
                    "id": "anl_eps_up",
                    "dataset_id": "ds_anl",
                    "category": "Analyst",
                    "type": "MATRIX",
                    "coverage": 0.91,
                },
                {
                    "id": "anl_eps_dn",
                    "dataset_id": "ds_anl",
                    "category": "Analyst",
                    "type": "MATRIX",
                    "coverage": 0.90,
                },
            ],
            operators=[{"name": "rank", "description": "Rank"}],
        ),
        min_coverage=0.70,
    )
    ctx = build_context(
        store,
        "analyst revision",
        used_field_ids=[],
        dataset_category="Analyst",
    )
    assert ctx.catalog_fields[0].field_id == "anl_eps_up"
    assert ctx.catalog_fields[1].field_id == "anl_eps_dn"
    assert any("BOOK PRINCIPLES [Analyst" in note for note in ctx.journal_summaries)
    reordered = prioritize_complementary_fields(
        [{"id": "x"}, {"id": "y_up"}, {"id": "y_dn"}], dataset_category="Analyst"
    )
    assert [r["id"] for r in reordered[:2]] == ["y_up", "y_dn"]


def test_diagnose_trial_flags_asi_robust_universe_and_japan_checks():
    th = load_thresholds()
    idea = _idea(expression="rank(mat_field)")
    metrics = {
        "sharpe": 3.2,
        "fitness": 2.4,
        "turnover": 0.08,
        "margin": 18.0,
        "self_correlation": 0.0,
        "production_correlation": 0.50,
        "max_single_year_pnl_share": 0.15,
        "sub_universe_sharpe": 2.3,
    }
    gates = evaluate_gates(
        metrics,
        "Regular",
        th,
        platform_checks={
            "sub_universe_sharpe_check": True,
            "is_ladder_check": True,
            "concentrated_weight_check": True,
        },
    )
    diag_robust = diagnose_trial(
        idea,
        metrics=metrics,
        gates=gates,
        failed_live_checks=["LOW_ROBUST_UNIVERSE_SHARPE.WITH_RATIO", "LOW_ROBUST_UNIVERSE_RETURNS"],
        thresholds=th,
    )
    assert diag_robust.action == "REFINE_ONE_SETTING"
    assert "Robust Universe" in diag_robust.reason

    diag_jpn = diagnose_trial(
        idea,
        metrics=metrics,
        gates=gates,
        failed_live_checks=["LOW_ASI_JPN_SHARPE"],
        thresholds=th,
    )
    assert diag_jpn.action == "REFINE_ONE_SETTING"
    assert "Japan" in diag_jpn.reason
