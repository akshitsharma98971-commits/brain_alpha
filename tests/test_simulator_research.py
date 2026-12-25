import json

import pytest

from brainlab.llm import AlphaIdea
from brainlab.research import ResearchRunner
from brainlab.simulator import (
    BrainSimulator,
    BudgetExceeded,
    StopRequested,
    TrialLedger,
)


def _idea(field_id="fund_quality"):
    return AlphaIdea.model_validate(
        {
            "hypothesis": "Quality firms are temporarily underpriced.",
            "inefficiency": "Investors underreact to improving cash conversion.",
            "counterparty": "Short-horizon earnings traders.",
            "horizon": "Several months",
            "expected_sign": "Positive",
            "fields": [field_id],
            "expression": f"rank({field_id})",
            "category_target": "Regular",
            "settings": {
                "instrumentType": "EQUITY",
                "region": "USA",
                "delay": 1,
                "universe": "TOP3000",
                "language": "FASTEXPR",
                "neutralization": "SECTOR",
                "truncation": 0.02,
                "decay": 3,
                "pasteurization": "ON",
                "unitHandling": "VERIFY",
                "nanHandling": "ON",
            },
            "why_not_a_clone": "It uses a cash conversion field, not price momentum.",
            "known_risks": ["Coverage may vary."],
        }
    )


class FakeResponse:
    def __init__(self, payload=None, *, status=200, headers=None):
        self.payload = payload or {}
        self.status_code = status
        self.headers = headers or {}
        self.content = json.dumps(self.payload).encode()

    def json(self):
        return self.payload


class FakeBrainClient:
    def __init__(self):
        self.calls = []
        self.responses = [
            FakeResponse(status=201, headers={"Location": "/simulations/123", "Retry-After": "0"}),
            FakeResponse({"status": "COMPLETE", "alpha": {"id": "alpha-1"}}),
        ]

    def request(self, method, path, **kwargs):
        self.calls.append((method, path, kwargs))
        return self.responses.pop(0)


def test_simulator_posts_once_polls_and_records_trial(tmp_path):
    client = FakeBrainClient()
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    simulator = BrainSimulator(
        client,
        ledger=ledger,
        stop_file=tmp_path / "STOP",
        sleep_fn=lambda _: None,
    )

    result = simulator.simulate(
        _idea(),
        hypothesis_id="h1",
        session_id="s1",
        session_budget=2,
        daily_cap=5,
    )

    assert result["alpha_id"] == "alpha-1"
    assert result["trial_id"] == 1
    assert [call[0] for call in client.calls] == ["POST", "GET"]
    assert client.calls[0][1] == "/simulations"
    assert client.calls[0][2]["json"]["settings"]["universe"] == "TOP3000"
    assert client.calls[0][2]["json"]["settings"]["visualization"] is False
    assert client.calls[0][2]["json"]["settings"]["testPeriod"] == "P0Y0M0D"
    assert client.calls[0][2]["json"]["settings"]["maxTrade"] == "OFF"
    assert ledger.counts("s1")[0] == 1


def test_simulator_polls_http_200_progress_until_complete(tmp_path):
    class ProgressClient:
        def __init__(self):
            self.responses = [
                FakeResponse(
                    status=201,
                    headers={"Location": "/simulations/99", "Retry-After": "0"},
                ),
                FakeResponse({"progress": 0.35}, status=200, headers={"Retry-After": "0"}),
                FakeResponse({"status": "COMPLETE", "alpha": "alpha-99"}, status=200),
            ]

        def request(self, method, path, **kwargs):
            return self.responses.pop(0)

    simulator = BrainSimulator(
        ProgressClient(),
        ledger=TrialLedger(tmp_path / "trials.sqlite3"),
        stop_file=tmp_path / "STOP",
        sleep_fn=lambda _: None,
    )

    result = simulator.simulate(
        _idea(),
        hypothesis_id="h1",
        session_id="s1",
        session_budget=2,
        daily_cap=5,
    )

    assert result["alpha_id"] == "alpha-99"


def test_simulator_enforces_hypothesis_budget(tmp_path):
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    ledger.start_trial(
        session_id="s1",
        hypothesis_id="h1",
        session_budget=5,
        daily_cap=5,
        hypothesis_cap=1,
    )
    with pytest.raises(BudgetExceeded, match="hypothesis"):
        ledger.start_trial(
            session_id="s1",
            hypothesis_id="h1",
            session_budget=5,
            daily_cap=5,
            hypothesis_cap=1,
        )


def test_stop_file_prevents_starting_simulation(tmp_path):
    stop = tmp_path / "STOP"
    stop.touch()
    client = FakeBrainClient()
    simulator = BrainSimulator(
        client, ledger=TrialLedger(tmp_path / "trials.sqlite3"), stop_file=stop
    )
    with pytest.raises(StopRequested):
        simulator.simulate(
            _idea(),
            hypothesis_id="h1",
            session_id="s1",
            session_budget=2,
            daily_cap=5,
        )
    assert not client.calls


class FakeCatalog:
    def search_fields(self, query, *, limit):
        return [
            {
                "id": f"field_{index}",
                "dataset_id": f"dataset_{index}",
                "category": "fundamental",
                "subcategory": "quality",
                "data_type": "MATRIX",
                "coverage": 0.9,
                "description": "Sanitized metadata",
            }
            for index in range(3)
        ]

    def search_operators(self, query="", *, limit):
        return [
            {
                "name": "rank",
                "category": "Cross Sectional",
                "description": "Cross-sectional rank",
            }
        ]


def test_research_context_accepts_live_operator_category_metadata():
    from brainlab.research import build_context

    context = build_context(FakeCatalog(), "cash conversion quality", used_field_ids=[])

    assert context.operator_catalog[0].category == "Cross Sectional"


def test_research_dry_run_builds_candidate_cards_without_simulation(tmp_path):
    generated = iter([_idea("field_0"), _idea("field_1"), _idea("field_2")])
    runner = ResearchRunner(
        catalog=FakeCatalog(),
        generator=lambda _: next(generated),
        simulator=None,
        brain_client=None,
        report_dir=tmp_path / "candidates",
    )
    rows = runner.run(
        "cash conversion quality",
        session_id="dry-run-session",
        session_budget=4,
        daily_cap=4,
        dry_run=True,
    )

    assert len(rows) == 3
    assert all(row["status"] == "DRY_RUN_VALIDATED" for row in rows)
    assert all(row["submission_status"] == "UNSUBMITTED" for row in rows)
    assert rows[0]["session_trial_count"] == 0
    assert (tmp_path / "candidates" / "research-dry-run-session.json").exists()
    assert len(list((tmp_path / "candidates").glob("candidate-*.md"))) == 3


def test_research_keeps_trying_until_pass_and_hides_failed_cards(tmp_path):
    class MultiFieldCatalog:
        def search_fields(self, query, *, limit):
            return [
                {
                    "id": f"field_{index}",
                    "dataset_id": f"dataset_{index}",
                    "category": "fundamental",
                    "subcategory": "quality",
                    "data_type": "MATRIX",
                    "coverage": 0.9,
                    "description": "Sanitized metadata",
                }
                for index in range(10)
            ]

        def search_operators(self, query="", *, limit):
            return [{"name": "rank", "category": "Cross Sectional", "description": "Rank"}]

    class LiveEvalClient:
        def __init__(self):
            self.sim_count = 0

        def request(self, method, path, **kwargs):
            if path == "/simulations":
                self.sim_count += 1
                return FakeResponse(
                    status=201,
                    headers={"Location": f"/simulations/{self.sim_count}", "Retry-After": "0"},
                )
            if path.startswith("/simulations/"):
                sim_id = path.rsplit("/", 1)[-1]
                return FakeResponse({"status": "COMPLETE", "alpha": f"alpha-{sim_id}"})
            if path.startswith("/alphas/") and path.endswith("/check"):
                passing = path.endswith("alpha-4/check")
                state = "PASS" if passing else "FAIL"
                return FakeResponse(
                    {
                        "is": {
                            "checks": [
                                {"name": "CONCENTRATED_WEIGHT", "result": state},
                                {
                                    "name": "LOW_SUB_UNIVERSE_SHARPE",
                                    "result": state,
                                    "value": 1.3 if passing else 0.1,
                                },
                                {"name": "IS_LADDER_SHARPE", "result": state},
                            ]
                        }
                    }
                )
            if path.endswith("/correlations/self"):
                return FakeResponse(
                    {
                        "schema": {"properties": [{"name": "id"}, {"name": "correlation"}]},
                        "records": [["old-1", 0.25]],
                    }
                )
            if path.endswith("/correlations/prod"):
                return FakeResponse({"max": 0.42, "min": -0.3})
            if path.endswith("/recordsets/yearly-stats"):
                return FakeResponse(
                    {
                        "schema": {"properties": [{"name": "year"}, {"name": "pnl"}]},
                        "records": [["2021", 100.0], ["2022", 100.0], ["2023", 100.0]],
                    }
                )
            if path.startswith("/alphas/"):
                passing = path.endswith("alpha-4")
                return FakeResponse(
                    {
                        "id": path.rsplit("/", 1)[-1],
                        "is": {
                            "sharpe": 1.9 if passing else 0.6,
                            "fitness": 1.2 if passing else 0.3,
                            "turnover": 0.12,
                            "margin": 0.0015,
                        },
                    }
                )
            raise AssertionError(f"Unexpected path: {path}")

    generated = iter([_idea(f"field_{i}") for i in range(6)])
    client = LiveEvalClient()
    simulator = BrainSimulator(
        client,
        ledger=TrialLedger(tmp_path / "trials.sqlite3"),
        stop_file=tmp_path / "STOP",
        sleep_fn=lambda _: None,
    )
    runner = ResearchRunner(
        catalog=MultiFieldCatalog(),
        generator=lambda _: next(generated),
        simulator=simulator,
        brain_client=client,
        report_dir=tmp_path / "candidates",
    )

    rows = runner.run(
        "cash conversion quality",
        session_id="live-loop",
        session_budget=6,
        daily_cap=10,
        stop_on_first_pass=True,
    )

    assert len(rows) == 4
    assert rows[0]["status"] == "PASSING_CANDIDATE"
    assert rows[0]["alpha_id"] == "alpha-4"
    assert rows[0]["metrics"]["margin"] == 15.0
    assert rows[0]["metrics"]["self_correlation"] == 0.25
    assert rows[0]["metrics"]["production_correlation"] == 0.42
    cards = list((tmp_path / "candidates").glob("candidate-*.md"))
    assert len(cards) == 1
