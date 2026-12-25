"""Local portfolio audit using only BRAIN API metadata and cached results."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests
import yaml

from brainlab.catalog import CatalogStore
from brainlab.client import BrainClient

DEFAULT_AUDIT_DB = Path("data/audit.sqlite3")
DEFAULT_AUDIT_REPORT = Path("reports/portfolio_audit.md")


class AuditError(RuntimeError):
    """Portfolio API data could not be interpreted safely."""


def _page_rows(payload: object) -> tuple[list[dict[str, Any]], object, int | None]:
    if isinstance(payload, list):
        return payload, None, None
    if not isinstance(payload, dict):
        raise AuditError("BRAIN alpha response has an unrecognized collection shape.")
    rows = payload.get("results", payload.get("data", payload.get("items")))
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise AuditError("BRAIN alpha response has no recognized result list.")
    next_url = payload.get("next")
    if next_url is not None and not isinstance(next_url, str):
        raise AuditError("BRAIN alpha pagination link has an unsupported format.")
    count = payload.get("count", payload.get("total"))
    try:
        count = int(count) if count is not None else None
    except (ValueError, TypeError):
        count = None
    return rows, next_url, count


def _fetch_alphas(client: BrainClient, *, status: str | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    next_url: str | None = None
    seen_pages: set[str] = set()
    while True:
        followed_link = next_url is not None
        if next_url:
            response = client.request("GET", next_url)
        else:
            params: dict[str, object] = {"limit": 50, "offset": offset}
            if status:
                params["status"] = status
            response = client.request("GET", "/users/self/alphas", params=params)
        page, next_page, total = _page_rows(response.json())
        if next_page == "":
            next_page = None
        if not page:
            break
        fingerprint = json.dumps(page, sort_keys=True, default=str)
        if fingerprint in seen_pages:
            raise AuditError("BRAIN repeated an alpha page; stopping safely.")
        seen_pages.add(fingerprint)
        rows.extend(page)
        if next_page is not None:
            next_url = next_page
            continue
        if followed_link:
            break
        next_url = None
        offset += len(page)
        if total is not None and len(rows) >= total:
            break
        if len(page) < 50:
            break
    return rows


def _request_optional(client: BrainClient, path: str) -> dict[str, Any] | None:
    try:
        response = client.request("GET", path)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code in (403, 404, 422):
            return None
        raise
    location = response.headers.get("Location")
    if response.status_code == 200 and not location:
        for _ in range(45):
            retry_hdr = response.headers.get("Retry-After")
            if not retry_hdr:
                break
            time.sleep(max(_retry_after(retry_hdr, 2.0), 1.2))
            response = client.request("GET", path)
            if response.status_code != 200:
                break
    payload = response.json() if response.content else {}
    if not isinstance(payload, dict):
        return {"value": payload}
    if response.status_code != 202 and not location:
        return payload
    poll_url = location
    if not poll_url:
        return None
    for _ in range(60):
        wait = _retry_after(response.headers.get("Retry-After"), 2.0)
        time.sleep(wait)
        response = client.request("GET", poll_url)
        if response.status_code in (200, 201, 204):
            body = response.json() if response.content else {}
            return body if isinstance(body, dict) else {"value": body}
        if response.status_code not in (202, 429):
            return None
    return None


def _retry_after(value: str | None, default: float) -> float:
    try:
        return max(0.0, min(float(value), 60.0)) if value else default
    except ValueError:
        return default


def _first_metric(payload: object, names: set[str]) -> float | None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            normalized_key = re.sub(r"[^a-z]", "", str(key).lower())
            if normalized_key in names:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    pass
        for value in payload.values():
            found = _first_metric(value, names)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = _first_metric(value, names)
            if found is not None:
                return found
    return None


def _metric(payload: object, *names: str) -> float | None:
    return _first_metric(payload, {re.sub(r"[^a-z]", "", name.lower()) for name in names})


def _recordset_links(payload: object) -> list[str]:
    links: list[str] = []
    allowed_relations = ("recordset", "pnl", "year", "performance")

    def visit(value: object, relation: str = "") -> None:
        if isinstance(value, dict):
            current_relation = relation
            rel_value = value.get("rel", value.get("name", ""))
            if rel_value:
                current_relation = str(rel_value).lower()
            if any(token in current_relation for token in allowed_relations):
                for key in ("href", "url"):
                    link = value.get(key)
                    if isinstance(link, str) and link and link not in links:
                        links.append(link)
            for key, nested in value.items():
                visit(nested, str(key).lower())
        elif isinstance(value, str) and any(token in relation for token in allowed_relations):
            if value.startswith(("/", "https://")) and value not in links:
                links.append(value)
        elif isinstance(value, list):
            for nested in value:
                visit(nested, relation)

    visit(payload)
    return links


def _yearly_records(payload: object) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if isinstance(payload, dict) and isinstance(payload.get("schema"), dict):
        properties = payload["schema"].get("properties")
        records = payload.get("records")
        if isinstance(properties, list) and isinstance(records, list):
            names = [
                re.sub(r"[^a-z]", "", str(prop.get("name", "")).lower())
                if isinstance(prop, dict)
                else ""
                for prop in properties
            ]
            if "year" in names and "pnl" in names:
                year_idx = names.index("year")
                pnl_idx = names.index("pnl")
                for record in records:
                    if isinstance(record, list) and max(year_idx, pnl_idx) < len(record):
                        try:
                            rows.append(
                                {"year": str(record[year_idx]), "pnl": float(record[pnl_idx])}
                            )
                        except (TypeError, ValueError):
                            pass
                if rows:
                    return rows

    def visit(value: object) -> None:
        if isinstance(value, dict):
            normalized = {
                re.sub(r"[^a-z]", "", str(key).lower()): item for key, item in value.items()
            }
            year = normalized.get("year")
            pnl = normalized.get("pnl", normalized.get("return", normalized.get("returns")))
            if year is not None and pnl is not None:
                try:
                    rows.append({"year": str(year), "pnl": float(pnl)})
                except (TypeError, ValueError):
                    pass
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    visit(payload)
    return rows


def _alpha_id(alpha: dict[str, Any]) -> str:
    value = alpha.get("id", alpha.get("alpha_id"))
    if value is None or str(value).strip() == "":
        raise AuditError("BRAIN returned an alpha without an ID.")
    return str(value)


def _metric_record(detail: dict[str, Any], alpha: dict[str, Any]) -> dict[str, Any]:
    def preferred(names: tuple[str, ...]) -> float | None:
        value = _metric(detail, *names)
        return value if value is not None else _metric(alpha, *names)

    metrics = {
        "sharpe": preferred(("sharpe", "sharpeRatio")),
        "fitness": preferred(("fitness",)),
        "turnover": preferred(("turnover",)),
        "returns": preferred(("returns", "annualizedReturns")),
        "margin": preferred(("margin",)),
        "drawdown": preferred(("drawdown", "maxDrawdown")),
        "self_correlation": None,
        "production_correlation": None,
        "oos_sharpe": preferred(("outOfSampleSharpe", "oosSharpe")),
        "live_sharpe": preferred(("liveSharpe", "live_sharpe")),
    }
    return metrics


def _field_families(expression: str, field_metadata: dict[str, dict[str, str]]) -> list[str]:
    families = set()
    for field_id, values in field_metadata.items():
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(field_id)}(?![A-Za-z0-9_])", expression):
            families.add(values.get("subcategory") or values.get("category") or "unknown")
    return sorted(families)


def _write_report(rows: list[dict[str, Any]], destination: Path, corr_threshold: float) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        rows,
        key=lambda row: (
            row["metrics"].get("production_correlation") is None,
            -(row["metrics"].get("production_correlation") or 0.0),
        ),
    )
    lines = [
        "# BRAIN Portfolio Audit",
        "",
        f"Generated: {datetime.now(UTC).isoformat()}",
        "",
        "All values are read from the account API. N/A means the API did not expose that value.",
        "",
        "## Alpha metrics",
        "",
        "| Alpha | Status | Category | Sharpe | Fitness | Turnover | Margin | "
        "Self corr | Prod corr | OOS Sharpe | Live Sharpe | Failures |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    def show(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.3f}"

    for row in ordered:
        metrics = row["metrics"]
        failures = ", ".join(row["failed_checks"]) or "N/A"
        lines.append(
            f"| {row['id']} | {row['status']} | {row['category']} | {show(metrics['sharpe'])} | "
            f"{show(metrics['fitness'])} | {show(metrics['turnover'])} | "
            f"{show(metrics['margin'])} | "
            f"{show(metrics['self_correlation'])} | "
            f"{show(metrics['production_correlation'])} | {show(metrics.get('oos_sharpe'))} | "
            f"{show(metrics.get('live_sharpe'))} | {failures} |"
        )
    crowded = [
        row
        for row in rows
        if row["metrics"].get("production_correlation") is not None
        and row["metrics"]["production_correlation"] >= corr_threshold
    ]
    lines.extend(["", "## Production correlation at or above threshold", ""])
    if crowded:
        for row in crowded:
            families = ", ".join(row["field_families"]) or "expression families unavailable"
            lines.append(f"- {row['id']}: likely crowded component(s): {families}.")
    else:
        lines.append("No alphas were reported at or above the configured threshold.")
    lines.extend(
        ["", "## Field-family concentration", "", "| Family | Alpha count |", "|---|---:|"]
    )
    family_counts: dict[str, int] = {}
    for row in rows:
        for family in row["field_families"]:
            family_counts[family] = family_counts.get(family, 0) + 1
    for family, count in sorted(family_counts.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| {family} | {count} |")
    lines.extend(["", "## Duplicate expressions", ""])
    duplicates: dict[str, list[str]] = {}
    for row in rows:
        expression = re.sub(r"\s+", "", str(row.get("expression", ""))).lower()
        if expression:
            duplicates.setdefault(expression, []).append(row["id"])
    duplicate_groups = [ids for ids in duplicates.values() if len(ids) > 1]
    if duplicate_groups:
        lines.extend(f"- {', '.join(ids)}" for ids in duplicate_groups)
    else:
        lines.append("No exact duplicate expressions were found.")
    yearly_rows = [(row["id"], yearly) for row in rows for yearly in row.get("yearly_records", [])]
    lines.extend(["", "## Yearly PnL recordsets", ""])
    if yearly_rows:
        lines.extend(["| Alpha | Year | PnL |", "|---|---:|---:|"])
        for alpha_id, yearly in yearly_rows:
            lines.append(f"| {alpha_id} | {yearly['year']} | {yearly['pnl']:.6g} |")
    else:
        lines.append("N/A: no year-by-year PnL recordsets were exposed by the account response.")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit_portfolio(
    client: BrainClient,
    *,
    database: Path = DEFAULT_AUDIT_DB,
    report: Path = DEFAULT_AUDIT_REPORT,
    correlation_threshold: float | None = None,
    status: str | None = None,
    refresh: bool = False,
) -> list[dict[str, Any]]:
    database.parent.mkdir(parents=True, exist_ok=True)
    catalog_fields = CatalogStore().search_fields("", limit=100000)
    field_metadata = {
        row["id"]: {
            "category": str(row["category"]),
            "subcategory": str(row["subcategory"]),
        }
        for row in catalog_fields
    }
    connection = sqlite3.connect(database)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS alpha_audit_cache (
            alpha_id TEXT PRIMARY KEY, collected_at TEXT NOT NULL, payload_json TEXT NOT NULL
        )"""
    )
    connection.commit()
    alpha_summaries = _fetch_alphas(client, status=status)
    results: list[dict[str, Any]] = []
    for alpha in alpha_summaries:
        alpha_id = _alpha_id(alpha)
        cached = (
            None
            if refresh
            else connection.execute(
                "SELECT payload_json FROM alpha_audit_cache WHERE alpha_id = ?", (alpha_id,)
            ).fetchone()
        )
        if cached:
            row = json.loads(cached[0])
        else:
            detail_response = client.request("GET", f"/alphas/{alpha_id}")
            detail = detail_response.json()
            if not isinstance(detail, dict):
                raise AuditError(f"BRAIN returned an invalid detail record for alpha {alpha_id}.")
            check = _request_optional(client, f"/alphas/{alpha_id}/check")
            self_corr = _request_optional(client, f"/alphas/{alpha_id}/correlations/self")
            prod_corr = _request_optional(client, f"/alphas/{alpha_id}/correlations/prod")
            recordsets = []
            for link in _recordset_links(detail):
                recordset = _request_optional(client, link)
                if recordset is not None:
                    recordsets.append(recordset)
            metrics = _metric_record(detail, alpha)
            metrics["self_correlation"] = _metric(self_corr, "correlation", "value")
            metrics["production_correlation"] = _metric(prod_corr, "correlation", "value")
            performance = {"detail": detail, "recordsets": recordsets}
            metrics["oos_sharpe"] = _metric(performance, "outOfSampleSharpe", "oosSharpe")
            metrics["live_sharpe"] = _metric(performance, "liveSharpe", "live_sharpe")
            yearly_records = _yearly_records(recordsets)
            raw_checks = check.get("checks", check) if isinstance(check, dict) else None
            failed_checks = []
            if isinstance(raw_checks, list):
                for item in raw_checks:
                    if isinstance(item, dict) and str(
                        item.get("result", item.get("status", ""))
                    ).lower() in {"fail", "failed", "false"}:
                        failed_checks.append(
                            str(item.get("name", item.get("check", "unknown check")))
                        )
            expression = str(
                detail.get("regular", detail.get("expression", alpha.get("regular", "")))
            )
            row = {
                "id": alpha_id,
                "status": str(detail.get("status", alpha.get("status", "unknown"))),
                "category": str(detail.get("category", alpha.get("category", "unknown"))),
                "expression": expression,
                "settings": detail.get("settings", alpha.get("settings", {})),
                "metrics": metrics,
                "checks": check,
                "failed_checks": failed_checks,
                "field_families": _field_families(expression, field_metadata),
                "detail": detail,
                "recordsets": recordsets,
                "yearly_records": yearly_records,
            }
            connection.execute(
                "INSERT OR REPLACE INTO alpha_audit_cache VALUES (?, ?, ?)",
                (
                    alpha_id,
                    datetime.now(UTC).isoformat(),
                    json.dumps(row, ensure_ascii=False, default=str),
                ),
            )
            connection.commit()
        results.append(row)
    connection.close()
    threshold = (
        correlation_threshold if correlation_threshold is not None else load_audit_threshold()
    )
    _write_report(results, report, threshold)
    return results


def load_audit_threshold(path: Path | None = None) -> float:
    threshold_path = path or Path(__file__).resolve().parents[2] / "config" / "thresholds.yaml"
    try:
        config = yaml.safe_load(threshold_path.read_text(encoding="utf-8"))
        value = float(config["audit"]["production_correlation_limit"])
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise AuditError("Could not read audit thresholds from config/thresholds.yaml.") from exc
    if not 0.0 <= value <= 1.0:
        raise AuditError("audit.production_correlation_limit must be between 0 and 1.")
    return value
