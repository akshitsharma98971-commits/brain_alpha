"""Phase 3 & 5 tests for simulator HTTP reliability, batch fallback, and concurrency."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import requests

from brainlab.ledger import TrialLedger
from brainlab.llm import AlphaIdea, SimulationSettings
from brainlab.simulator import BrainSimulator, SimulationError, SimulationTask


def _make_idea(expr: str = "rank(close)") -> AlphaIdea:
    return AlphaIdea(
        hypothesis="Test hypothesis",
        inefficiency="Test inefficiency",
        counterparty="Noise traders",
        horizon="5d",
        expected_sign="positive",
        failure_conditions="Regime shift",
        falsification_test="Sharpe < 1.0",
        why_not_a_clone="Distinct mechanism",
        known_risks=["Turnover drag"],
        expression=expr,
        fields=["close"],
        category_target="Regular",
        dataset_category="Fundamental",
        settings=SimulationSettings(
            instrumentType="EQUITY",
            region="USA",
            universe="TOP3000",
            delay=1,
            decay=3,
            neutralization="SUBINDUSTRY",
            truncation=0.02,
            pasteurization="ON",
            unitHandling="VERIFY",
            nanHandling="OFF",
            language="FASTEXPR",
        ),
    )


class _DummyResponse:
    def __init__(
        self,
        status_code: int = 200,
        json_data: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._json = json_data
        self.headers = headers or {}
        self.content = b"{}" if json_data is not None else b""
        self.text = ""

    def json(self) -> Any:
        return self._json


def _http_error(
    status_code: int, message: str = "err", retry_after: str | None = None
) -> requests.HTTPError:
    headers = {"Retry-After": retry_after} if retry_after else {}
    resp = _DummyResponse(status_code=status_code, json_data={"detail": message}, headers=headers)
    err = requests.HTTPError(message, response=resp)
    return err


def test_http_400_batch_fallback_reuses_trials_and_budgets(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    calls: list[tuple[str, Any]] = []

    class _Client:
        def request(self, method: str, path: str, **kwargs: Any) -> Any:
            payload = kwargs.get("json")
            calls.append((path, payload))
            if method == "POST" and isinstance(payload, list):
                raise _http_error(400, "multi-sim unsupported")
            if method == "POST" and isinstance(payload, dict):
                idx = len([c for c in calls if isinstance(c[1], dict)])
                return _DummyResponse(
                    201,
                    json_data={"status": "COMPLETE", "alpha": f"A{idx}"},
                    headers={"Location": f"/simulations/S{idx}"},
                )
            return _DummyResponse(200, json_data={"status": "COMPLETE", "alpha": "A1"})

    sim = BrainSimulator(
        _Client(), ledger=ledger, stop_file=tmp_path / "NO_STOP", sleep_fn=lambda _: None
    )
    tasks = [
        SimulationTask(idea=_make_idea("rank(close)"), hypothesis_id="h1", candidate_index=0),
        SimulationTask(idea=_make_idea("rank(open)"), hypothesis_id="h2", candidate_index=1),
    ]
    res = sim.simulate_batch(
        tasks, session_id="s1", session_budget=2, daily_cap=2, hypothesis_cap=2, batch_size=10
    )
    assert len(res) == 2
    assert all(r["ok"] for r in res)
    s_cnt, d_cnt = ledger.counts("s1")
    assert s_cnt == 2
    assert d_cnt == 2
    trials = ledger.recent_trials(limit=10)
    assert len(trials) == 2
    assert all(t["http_attempts"] == 2 for t in trials)
    assert all(t["logical_attempts"] == 1 for t in trials)


def test_http_429_and_500_and_timeout(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "trials.sqlite3")

    class _Client429:
        def __init__(self) -> None:
            self.n = 0

        def request(self, method: str, path: str, **kwargs: Any) -> Any:
            self.n += 1
            if method == "GET" and self.n == 2:
                return _DummyResponse(429, json_data={}, headers={"Retry-After": "0.01"})
            if method == "POST":
                return _DummyResponse(201, headers={"Location": "/simulations/S429"})
            return _DummyResponse(200, json_data={"status": "COMPLETE", "alpha": "A429"})

    sim_429 = BrainSimulator(
        _Client429(), ledger=ledger, stop_file=tmp_path / "NO_STOP", sleep_fn=lambda _: None
    )
    out = sim_429.simulate(
        _make_idea(), hypothesis_id="h429", session_id="s429", session_budget=5, daily_cap=5
    )
    assert out["alpha_id"] == "A429"

    class _Client500:
        def request(self, method: str, path: str, **kwargs: Any) -> Any:
            raise _http_error(500, "internal server error")

    sim_500 = BrainSimulator(
        _Client500(), ledger=ledger, stop_file=tmp_path / "NO_STOP", sleep_fn=lambda _: None
    )
    with pytest.raises(requests.HTTPError):
        sim_500.simulate(
            _make_idea(), hypothesis_id="h500", session_id="s500", session_budget=5, daily_cap=5
        )

    class _ClientTimeout:
        def request(self, method: str, path: str, **kwargs: Any) -> Any:
            raise requests.Timeout("timed out")

    sim_to = BrainSimulator(
        _ClientTimeout(), ledger=ledger, stop_file=tmp_path / "NO_STOP", sleep_fn=lambda _: None
    )
    with pytest.raises(requests.Timeout):
        sim_to.simulate(
            _make_idea(), hypothesis_id="hto", session_id="sto", session_budget=5, daily_cap=5
        )


def test_missing_location_header_raises_and_marks_failed(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "trials.sqlite3")

    class _ClientNoLoc:
        def request(self, method: str, path: str, **kwargs: Any) -> Any:
            return _DummyResponse(202, json_data={"status": "PENDING"}, headers={})

    sim = BrainSimulator(
        _ClientNoLoc(), ledger=ledger, stop_file=tmp_path / "NO_STOP", sleep_fn=lambda _: None
    )
    with pytest.raises(SimulationError):
        sim.simulate(
            _make_idea(), hypothesis_id="hnoloc", session_id="snoloc", session_budget=5, daily_cap=5
        )
    latest = ledger.recent_trials(limit=1)[0]
    assert latest["status"] == "FAILED"
    assert latest["platform_accepted"] == 0


def test_partial_batch_completion_and_duplicate_retry(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "trials.sqlite3")

    class _ClientPartial:
        def request(self, method: str, path: str, **kwargs: Any) -> Any:
            if method == "POST":
                return _DummyResponse(201, headers={"Location": "/simulations/PARENT1"})
            if path == "/simulations/PARENT1":
                return _DummyResponse(
                    200,
                    json_data={"status": "COMPLETE", "children": ["C1", "C2"]},
                )
            if path == "/simulations/C1":
                return _DummyResponse(200, json_data={"status": "COMPLETE", "alpha": "AC1"})
            return _DummyResponse(200, json_data={"status": "ERROR", "message": "bad child"})

    sim = BrainSimulator(
        _ClientPartial(), ledger=ledger, stop_file=tmp_path / "NO_STOP", sleep_fn=lambda _: None
    )
    tasks = [
        SimulationTask(idea=_make_idea("rank(close)"), hypothesis_id="hp1", candidate_index=0),
        SimulationTask(idea=_make_idea("rank(open)"), hypothesis_id="hp2", candidate_index=1),
    ]
    res = sim.simulate_batch(
        tasks, session_id="spart", session_budget=5, daily_cap=5, batch_size=10
    )
    by_idx = {r["candidate_index"]: r for r in res}
    assert by_idx[0]["ok"] is True
    assert by_idx[0]["alpha_id"] == "AC1"
    assert by_idx[1]["ok"] is False


def test_stop_file_and_interrupted_session_pending_trials(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    stop_file = tmp_path / "STOP"
    stop_file.write_text("halt", encoding="utf-8")

    class _ClientUnused:
        def request(self, method: str, path: str, **kwargs: Any) -> Any:
            raise AssertionError("Should not call API when STOP exists")

    sim = BrainSimulator(_ClientUnused(), ledger=ledger, stop_file=stop_file)
    tasks = [SimulationTask(idea=_make_idea(), hypothesis_id="hs", candidate_index=0)]
    res = sim.simulate_batch(tasks, session_id="sstop", session_budget=5, daily_cap=5)
    assert res[0]["status"] == "STOP_REQUESTED"

    tid = ledger.start_trial(
        session_id="s_int",
        hypothesis_id="h_int",
        session_budget=5,
        daily_cap=5,
        hypothesis_cap=5,
        expression="rank(close)",
    )
    ledger.record_simulation_id(tid, "SIM_INTERRUPTED_1")
    pending = ledger.pending_trials()
    assert any(p["simulation_id"] == "SIM_INTERRUPTED_1" for p in pending)


def test_concurrent_budget_reservations_enforce_exact_cap(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "trials.sqlite3")
    barrier = threading.Barrier(8)
    successes: list[int] = []
    failures: list[str] = []
    lock = threading.Lock()

    def _worker(i: int) -> None:
        barrier.wait()
        try:
            tid = ledger.start_trial(
                session_id="conc_s",
                hypothesis_id=f"h_{i}",
                session_budget=4,
                daily_cap=4,
                hypothesis_cap=2,
                expression="rank(close)",
            )
            with lock:
                successes.append(tid)
        except Exception as exc:
            with lock:
                failures.append(type(exc).__name__)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(8)))

    assert len(successes) == 4
    assert len(failures) == 4
    s_cnt, d_cnt = ledger.counts("conc_s")
    assert s_cnt == 4
    assert d_cnt == 4
