import json

from brainlab.audit import (
    _metric_record,
    _recordset_links,
    _yearly_records,
    audit_portfolio,
)


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status_code = status
        self.headers = {}
        self.content = json.dumps(payload).encode()

    def json(self):
        return self.payload


class FakeAuditClient:
    def __init__(self):
        self.calls = []

    def request(self, method, path, **kwargs):
        self.calls.append(path)
        responses = {
            "/users/self/alphas": FakeResponse(
                [{"id": "a1", "status": "ACTIVE", "regular": "rank(field_one)"}]
            ),
            "/alphas/a1": FakeResponse(
                {
                    "id": "a1",
                    "status": "ACTIVE",
                    "category": "Regular",
                    "regular": "rank(field_one)",
                    "settings": {"region": "USA", "delay": 1},
                    "is": {"sharpe": 1.7, "fitness": 1.1, "turnover": 0.2, "margin": 15},
                }
            ),
            "/alphas/a1/check": FakeResponse(
                {"checks": [{"name": "Weight concentration", "result": "FAIL"}]}
            ),
            "/alphas/a1/correlations/self": FakeResponse({"correlation": 0.3}),
            "/alphas/a1/correlations/prod": FakeResponse({"correlation": 0.62}),
        }
        return responses[path]


def test_metric_record_keeps_zero_and_extracts_nested_metrics():
    metrics = _metric_record({"is": {"sharpe": 0, "fitness": 1.0}}, {"sharpe": 2.0})

    assert metrics["sharpe"] == 0
    assert metrics["fitness"] == 1.0


def test_recordset_links_are_discovered_from_response_relations():
    detail = {
        "links": [
            {"rel": "recordsets", "href": "/alphas/a1/recordsets"},
            {"rel": "self", "href": "/alphas/a1"},
        ]
    }

    assert _recordset_links(detail) == ["/alphas/a1/recordsets"]
    assert _yearly_records({"records": [{"year": 2024, "pnl": 12.5}]}) == [
        {"year": "2024", "pnl": 12.5}
    ]


def test_audit_caches_details_and_writes_private_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = FakeAuditClient()
    database = tmp_path / "data" / "audit.sqlite3"
    report = tmp_path / "reports" / "portfolio_audit.md"

    first = audit_portfolio(client, database=database, report=report, correlation_threshold=0.60)
    calls_after_first = len(client.calls)
    second = audit_portfolio(client, database=database, report=report, correlation_threshold=0.60)

    assert first[0]["failed_checks"] == ["Weight concentration"]
    assert first[0]["metrics"]["production_correlation"] == 0.62
    assert len(client.calls) == calls_after_first + 1
    assert second[0]["id"] == "a1"
    text = report.read_text(encoding="utf-8")
    assert "a1" in text
    assert "production correlation" in text.lower()
    assert "unknown" not in text
