import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from brainlab.ui import create_ui_server


def _request_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_ui_server_endpoints_and_antigravity_bridge(tmp_path: Path) -> None:
    (tmp_path / "ledger").mkdir()
    (tmp_path / "ledger" / "experiments_summary.json").write_text(
        json.dumps(
            {
                "trials": [
                    {
                        "trial_id": 1,
                        "alpha_id": "abc123",
                        "region": "CHN",
                        "delay": 1,
                        "dataset_category": "Model",
                        "decision": "PASS_UNSUBMITTED",
                        "sharpe": 1.95,
                        "fitness": 1.2,
                        "turnover": 0.14,
                        "margin": 8.5,
                        "production_correlation": 0.42,
                        "expression": "rank(close)",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "queue").mkdir()
    (tmp_path / "queue" / "candidates.json").write_text(
        json.dumps(
            [
                {
                    "hypothesis": "Test hypothesis",
                    "inefficiency": "Delayed reaction",
                    "counterparty": "Retail",
                    "horizon": "10d",
                    "expected_sign": "+1",
                    "failure_conditions": "High vol",
                    "falsification_test": "Placebo sign flip",
                    "dataset_category": "Model",
                    "why_not_a_clone": "Unique field",
                    "known_risks": "Crowding",
                    "category_target": "Regular",
                    "expression": "rank(close)",
                }
            ]
        ),
        encoding="utf-8",
    )

    server = create_ui_server(host="127.0.0.1", port=0, root_dir=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "BRAIN Alpha Lab Studio" in html

        status, overview = _request_json(f"{base}/api/overview")
        assert status == 200
        assert overview["manual_only"] is True
        assert overview["counts"]["passed"] == 1
        assert overview["queue"]["has_candidates"] is True

        status, trials = _request_json(f"{base}/api/trials?region=CHN&min_sharpe=1.5")
        assert status == 200
        assert len(trials["trials"]) == 1
        assert trials["trials"][0]["alpha_id"] == "abc123"

        status, saved = _request_json(
            f"{base}/api/request",
            method="POST",
            payload={
                "region": "USA",
                "universe": "TOP3000",
                "delay": 1,
                "dataset_category": "Analyst",
                "theme": "EPS dispersion",
                "target_prod_corr": 0.55,
                "count": 4,
            },
        )
        assert status == 200
        assert saved["saved"]["status"] == "PENDING_ANTIGRAVITY"
        assert (tmp_path / "queue" / "ui_request.json").exists()

        status, queue_data = _request_json(f"{base}/api/queue")
        assert status == 200
        assert queue_data["ui_request"]["theme"] == "EPS dispersion"
        assert len(queue_data["candidates"]) == 1

        status, stop_res = _request_json(
            f"{base}/api/stop", method="POST", payload={"active": True}
        )
        assert status == 200
        assert stop_res["stop_active"] is True
        assert (tmp_path / "STOP").exists()

        status, stop_res = _request_json(
            f"{base}/api/stop", method="POST", payload={"active": False}
        )
        assert status == 200
        assert stop_res["stop_active"] is False
        assert not (tmp_path / "STOP").exists()
    finally:
        server.shutdown()
        server.server_close()
