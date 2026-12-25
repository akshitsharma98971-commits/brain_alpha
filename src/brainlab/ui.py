"""Local web studio for BRAIN Alpha Lab with Antigravity queue integration."""

from __future__ import annotations

import json
import sqlite3
import webbrowser
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from brainlab.agent_workflow import load_candidates_payload, validate_agent_candidates
from brainlab.catalog import CatalogStore
from brainlab.ledger import TrialLedger
from brainlab.pyramid import find_pyramid_gaps
from brainlab.validation import load_thresholds

STATIC_DIR = Path(__file__).resolve().parent / "ui_static"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _read_json_file(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_trials_rows(root: Path, limit: int = 200) -> list[dict[str, Any]]:
    """Load recent simulation trials from SQLite, falling back to sanitized ledger JSON."""
    db_path = root / "data" / "trials.sqlite3"
    if db_path.exists():
        ledger = TrialLedger(db_path)
        return ledger.recent_trials(limit=limit)
    summary = _read_json_file(root / "ledger" / "experiments_summary.json")
    if isinstance(summary, dict) and isinstance(summary.get("trials"), list):
        return list(summary["trials"])[:limit]
    return []


def _compute_overview(root: Path) -> dict[str, Any]:
    """Compute dashboard overview metrics without exposing any credentials or session data."""
    db_path = root / "data" / "trials.sqlite3"
    catalog_path = root / "data" / "catalog.sqlite3"
    counts: dict[str, int] = {}
    if db_path.exists():
        counts = TrialLedger(db_path).counts()
        source = "data/trials.sqlite3"
    else:
        trials = _load_trials_rows(root, limit=5000)
        counts = {
            "total": len(trials),
            "passed": sum(
                1 for row in trials if row.get("decision") == "PASS_UNSUBMITTED"
            ),
            "rejected": sum(
                1 for row in trials if row.get("decision") == "REJECTED_GATES"
            ),
            "errors": sum(
                1 for row in trials if row.get("status") == "SIMULATION_ERROR"
            ),
        }
        source = "ledger/experiments_summary.json"

    catalog_stats = {"fields": 0, "operators": 0, "datasets": 0}
    if catalog_path.exists():
        try:
            catalog_stats = CatalogStore(catalog_path).stats()
        except sqlite3.Error:
            catalog_stats = {"fields": 0, "operators": 0, "datasets": 0}

    candidates_path = root / "queue" / "candidates.json"
    request_path = root / "queue" / "ui_request.json"
    brief_path = root / "queue" / "agent_brief.json"
    return {
        "source": source,
        "counts": counts,
        "catalog": catalog_stats,
        "stop_active": (root / "STOP").exists(),
        "queue": {
            "has_request": request_path.exists(),
            "has_brief": brief_path.exists(),
            "has_candidates": candidates_path.exists(),
        },
        "manual_only": True,
        "timestamp_utc": _utc_now(),
    }


def _filter_trials(
    trials: list[dict[str, Any]],
    *,
    region: str = "",
    decision: str = "",
    search: str = "",
    min_sharpe: float | None = None,
    max_prod_corr: float | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    region_u = region.strip().upper()
    decision_u = decision.strip().upper()
    query = search.strip().lower()
    filtered: list[dict[str, Any]] = []
    for row in trials:
        if region_u and str(row.get("region", "")).upper() != region_u:
            continue
        if decision_u:
            row_dec = str(row.get("decision") or row.get("status") or "").upper()
            if decision_u not in row_dec:
                continue
        if min_sharpe is not None:
            sh = row.get("sharpe")
            if sh is None or float(sh) < min_sharpe:
                continue
        if max_prod_corr is not None:
            pc = row.get("production_correlation")
            if pc is not None and float(pc) > max_prod_corr:
                continue
        if query:
            haystack = " ".join(
                str(row.get(k, "") or "")
                for k in ("alpha_id", "expression", "dataset_category", "diagnosis")
            ).lower()
            if query not in haystack:
                continue
        filtered.append(row)
        if len(filtered) >= limit:
            break
    return filtered


def _load_queue_state(root: Path) -> dict[str, Any]:
    """Return current Antigravity queue files (ui_request, agent_brief summary, candidates)."""
    request_data = _read_json_file(root / "queue" / "ui_request.json")
    brief_data = _read_json_file(root / "queue" / "agent_brief.json")
    candidates_path = root / "queue" / "candidates.json"
    candidates_raw = _read_json_file(candidates_path)

    brief_summary = None
    if isinstance(brief_data, dict):
        brief_summary = {
            "region": brief_data.get("region"),
            "delay": brief_data.get("delay"),
            "dataset_category": brief_data.get("dataset_category"),
            "theme": brief_data.get("theme"),
            "fields_count": len(brief_data.get("catalog_fields") or []),
            "operators_count": len(brief_data.get("operators") or []),
        }

    candidates_list: list[dict[str, Any]] = []
    if isinstance(candidates_raw, list):
        candidates_list = candidates_raw
    elif isinstance(candidates_raw, dict):
        if isinstance(candidates_raw.get("ideas"), list):
            candidates_list = candidates_raw["ideas"]
        elif isinstance(candidates_raw.get("candidates"), list):
            candidates_list = candidates_raw["candidates"]
        else:
            candidates_list = [candidates_raw]

    return {
        "ui_request": request_data,
        "agent_brief": brief_summary,
        "candidates": candidates_list,
        "candidates_path": "queue/candidates.json",
    }


def _save_ui_request(root: Path, body: dict[str, Any]) -> dict[str, Any]:
    """Persist a structured alpha research request for Antigravity in queue/ui_request.json."""
    region = str(body.get("region") or "USA").strip().upper()
    delay = int(body.get("delay") or 1)
    universe = str(body.get("universe") or "TOP3000").strip().upper()
    category = str(body.get("dataset_category") or "").strip()
    theme = str(body.get("theme") or "").strip()
    target_pc = float(body.get("target_prod_corr") or 0.60)
    count = max(1, min(int(body.get("count") or 5), 20))
    notes = str(body.get("notes") or "").strip()

    if not theme and not category:
        raise ValueError("Provide at least a theme/prompt or dataset_category.")

    payload = {
        "region": region,
        "delay": delay,
        "universe": universe,
        "dataset_category": category,
        "theme": theme or f"Orthogonal {region} {category} alpha",
        "target_prod_corr": target_pc,
        "count": count,
        "notes": notes,
        "status": "PENDING_ANTIGRAVITY",
        "updated_at_utc": _utc_now(),
    }
    target = root / "queue" / "ui_request.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _validate_queue_candidates(root: Path, theme: str = "UI validation") -> list[dict[str, Any]]:
    """Run local static FastExpr validation on queue/candidates.json without API calls."""
    candidates_path = root / "queue" / "candidates.json"
    if not candidates_path.exists():
        raise FileNotFoundError("queue/candidates.json does not exist yet.")
    payload = load_candidates_payload(candidates_path)
    catalog = CatalogStore(root / "data" / "catalog.sqlite3")
    ledger = TrialLedger(root / "data" / "trials.sqlite3")
    thresholds = load_thresholds(root / "config" / "thresholds.yaml")
    return validate_agent_candidates(
        payload,
        catalog=catalog,
        ledger=ledger,
        thresholds=thresholds,
        theme=theme,
    )


def _search_catalog(
    root: Path,
    *,
    query: str = "",
    category: str = "",
    min_coverage: float = 0.70,
    limit: int = 80,
) -> dict[str, Any]:
    catalog_path = root / "data" / "catalog.sqlite3"
    if not catalog_path.exists():
        return {"fields": [], "operators": [], "catalog_exists": False}
    catalog = CatalogStore(catalog_path)
    fields: list[dict[str, Any]]
    if category.strip():
        fields = catalog.search_fields_by_category(
            category.strip(), min_coverage=min_coverage, limit=limit
        )
        if query.strip():
            q = query.strip().lower()
            fields = [
                row
                for row in fields
                if q in str(row.get("id", "")).lower()
                or q in str(row.get("description", "")).lower()
                or q in str(row.get("dataset", "")).lower()
            ]
    else:
        fields = catalog.search_fields(query.strip(), limit=limit)
        fields = [
            row
            for row in fields
            if row.get("coverage") is None or float(row["coverage"]) >= min_coverage
        ]
    ops = catalog.list_operators(limit=250)
    if query.strip():
        q = query.strip().lower()
        ops = [
            op
            for op in ops
            if q in str(op.get("name", "")).lower()
            or q in str(op.get("description", "")).lower()
        ]
    return {"fields": fields[:limit], "operators": ops[:80], "catalog_exists": True}


def _pyramid_gaps(root: Path, *, region: str = "USA", delay: int = 1) -> list[dict[str, Any]]:
    catalog_path = root / "data" / "catalog.sqlite3"
    if not catalog_path.exists():
        return []
    catalog = CatalogStore(catalog_path)
    ledger = TrialLedger(root / "data" / "trials.sqlite3")
    thresholds = load_thresholds(root / "config" / "thresholds.yaml")
    gaps = find_pyramid_gaps(
        catalog,
        ledger,
        region=region.upper(),
        delay=delay,
        min_coverage=float(thresholds["catalog"]["min_field_coverage"]),
    )
    return [gap.model_dump() for gap in gaps]


def _make_handler(root: Path) -> type[BaseHTTPRequestHandler]:
    """Build a request handler bound to a specific workspace root directory."""

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, data: Any) -> None:
            body = json.dumps(data, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_path: Path) -> None:
            if not html_path.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI template not found."})
                return
            body = html_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("Request body must be a JSON object.")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            try:
                if parsed.path in {"/", "/index.html"}:
                    self._send_html(STATIC_DIR / "index.html")
                    return
                if parsed.path == "/api/overview":
                    self._send_json(HTTPStatus.OK, _compute_overview(root))
                    return
                if parsed.path == "/api/trials":
                    limit = int(qs.get("limit", ["120"])[0])
                    min_sh_raw = qs.get("min_sharpe", [""])[0].strip()
                    max_pc_raw = qs.get("max_prod_corr", [""])[0].strip()
                    rows = _load_trials_rows(root, limit=max(limit, 500))
                    filtered = _filter_trials(
                        rows,
                        region=qs.get("region", [""])[0],
                        decision=qs.get("decision", [""])[0],
                        search=qs.get("q", [""])[0],
                        min_sharpe=float(min_sh_raw) if min_sh_raw else None,
                        max_prod_corr=float(max_pc_raw) if max_pc_raw else None,
                        limit=limit,
                    )
                    self._send_json(HTTPStatus.OK, {"trials": filtered, "total": len(rows)})
                    return
                if parsed.path == "/api/queue":
                    self._send_json(HTTPStatus.OK, _load_queue_state(root))
                    return
                if parsed.path == "/api/pyramid":
                    region = qs.get("region", ["USA"])[0]
                    delay = int(qs.get("delay", ["1"])[0])
                    self._send_json(
                        HTTPStatus.OK,
                        {"gaps": _pyramid_gaps(root, region=region, delay=delay)},
                    )
                    return
                if parsed.path == "/api/catalog":
                    self._send_json(
                        HTTPStatus.OK,
                        _search_catalog(
                            root,
                            query=qs.get("q", [""])[0],
                            category=qs.get("category", [""])[0],
                            limit=int(qs.get("limit", ["80"])[0]),
                        ),
                    )
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {parsed.path}"})
            except (ValueError, OSError, sqlite3.Error) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            try:
                body = self._read_json_body()
                if parsed.path == "/api/request":
                    saved = _save_ui_request(root, body)
                    self._send_json(HTTPStatus.OK, {"saved": saved})
                    return
                if parsed.path == "/api/validate":
                    results = _validate_queue_candidates(
                        root, theme=str(body.get("theme") or "UI validation")
                    )
                    self._send_json(HTTPStatus.OK, {"results": results})
                    return
                if parsed.path == "/api/stop":
                    stop_path = root / "STOP"
                    active = bool(body.get("active", True))
                    if active:
                        stop_path.write_text("", encoding="utf-8")
                    elif stop_path.exists():
                        stop_path.unlink()
                    self._send_json(HTTPStatus.OK, {"stop_active": stop_path.exists()})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {parsed.path}"})
            except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return StudioHandler


def create_ui_server(
    host: str = "127.0.0.1",
    port: int = 8501,
    root_dir: Path | None = None,
) -> ThreadingHTTPServer:
    """Create the local ThreadingHTTPServer for BRAIN Alpha Lab Studio."""
    root = (root_dir or Path.cwd()).resolve()
    return ThreadingHTTPServer((host, port), _make_handler(root))


def serve_ui(
    host: str = "127.0.0.1",
    port: int = 8501,
    root_dir: Path | None = None,
    open_browser: bool = True,
) -> None:
    """Run the local BRAIN Alpha Lab Studio web server until interrupted."""
    server = create_ui_server(host=host, port=port, root_dir=root_dir)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
