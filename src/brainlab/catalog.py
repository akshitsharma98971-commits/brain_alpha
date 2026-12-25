"""BRAIN dataset, field, and operator catalog synchronization into local SQLite."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from brainlab.client import BrainClient

DEFAULT_DB_PATH = Path("data/catalog.sqlite3")
DEFAULT_THRESHOLD_PATH = Path(__file__).resolve().parents[2] / "config" / "thresholds.yaml"
PAGE_SIZE = 50


class CatalogError(RuntimeError):
    """Catalog response or local catalog data was not usable."""


@dataclass(frozen=True)
class CatalogSnapshot:
    datasets: list[dict[str, Any]]
    fields: list[dict[str, Any]]
    operators: list[dict[str, Any]]


def load_coverage_threshold(path: Path = DEFAULT_THRESHOLD_PATH) -> float:
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        threshold = float(config["catalog"]["min_field_coverage"])
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise CatalogError(f"Could not read catalog coverage threshold from {path}.") from exc
    if not 0.0 <= threshold <= 1.0:
        raise CatalogError("catalog.min_field_coverage must be between 0 and 1.")
    return threshold


def _collection_page(payload: object) -> tuple[list[dict[str, Any]], object, int | None]:
    if isinstance(payload, list):
        rows, next_page, total = payload, None, len(payload)
    elif isinstance(payload, dict):
        rows = payload.get("results", payload.get("data", payload.get("items")))
        next_page = payload.get("next")
        total_value = payload.get("count", payload.get("total"))
        total = _optional_count(total_value)
    else:
        rows, next_page, total = None, None, None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise CatalogError("BRAIN catalog response did not contain a recognized result list.")
    if next_page is not None and not isinstance(next_page, str):
        raise CatalogError("BRAIN catalog pagination link had an unsupported format.")
    return rows, next_page, total


def _fetch_collection(
    client: BrainClient,
    endpoint: str,
    filters: dict[str, object],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    next_url: str | None = None
    seen_next: set[str] = set()
    seen_pages: set[str] = set()
    offset = 0
    total: int | None = None

    while True:
        followed_link = next_url is not None
        if next_url:
            if next_url in seen_next:
                raise CatalogError("BRAIN repeated a catalog pagination link; stopping safely.")
            seen_next.add(next_url)
            response = client.request("GET", next_url)
        else:
            params = {**filters, "limit": PAGE_SIZE, "offset": offset}
            response = client.request("GET", endpoint, params=params)
        page, next_page, page_total = _collection_page(response.json())
        if next_page == "":
            next_page = None
        if total is None:
            total = page_total
        if not page:
            break
        fingerprint = hashlib.sha256(
            json.dumps(page, sort_keys=True, ensure_ascii=False, default=str).encode()
        ).hexdigest()
        if fingerprint in seen_pages:
            raise CatalogError("BRAIN repeated a catalog page; stopping safely.")
        seen_pages.add(fingerprint)
        records.extend(page)
        if next_page is not None:
            next_url = next_page
            continue
        if followed_link:
            break
        next_url = None
        offset += len(page)
        if total is not None and len(records) >= total:
            break
        if len(page) < PAGE_SIZE:
            break
    return records


def _record_id(record: dict[str, Any], *, label: str) -> str:
    value = record.get("id")
    if value is None or str(value).strip() == "":
        raise CatalogError(f"BRAIN returned a {label} without an ID.")
    return str(value)


def _dataset_id(record: dict[str, Any], fallback: str = "") -> str:
    value = record.get("dataset_id", "")
    if not value:
        value = record.get("dataset", "")
    if isinstance(value, dict):
        value = value.get("id", "")
    return str(value or fallback)


def _coverage_fraction(value: object) -> float | None:
    if value is None:
        return None
    try:
        text = str(value).strip()
        if text.endswith("%"):
            result = float(text[:-1]) / 100.0
        else:
            result = float(text)
            if 1.0 < result <= 100.0:
                result /= 100.0
    except ValueError:
        return None
    return result if 0.0 <= result <= 1.0 else None


def _optional_count(value: object) -> int | None:
    try:
        return int(value) if value is not None else None
    except (ValueError, TypeError):
        return None


def _label(value: object) -> str:
    if isinstance(value, dict):
        return str(value.get("name") or value.get("id") or "")
    return str(value or "")


def _usage_count(record: dict[str, Any]) -> int | None:
    return _optional_count(
        record.get("usage_count", record.get("usageCount", record.get("userCount")))
    )


def fetch_catalog(
    client: BrainClient,
    *,
    region: str = "USA",
    delay: int = 1,
    universe: str = "TOP3000",
    progress_fn: Callable[[str], None] | None = None,
) -> CatalogSnapshot:
    filters: dict[str, object] = {
        "instrumentType": "EQUITY",
        "region": region,
        "delay": delay,
        "universe": universe,
    }
    if progress_fn:
        progress_fn(f"Fetching datasets for {region} {universe} (delay={delay})...")
    datasets = _fetch_collection(client, "/data-sets", filters)
    if progress_fn:
        progress_fn(f"Found {len(datasets)} datasets. Syncing data fields...")
    fields: list[dict[str, Any]] = []
    for index, dataset in enumerate(datasets, start=1):
        dataset_id = _record_id(dataset, label="dataset")
        if progress_fn:
            progress_fn(f"Syncing dataset {index}/{len(datasets)}: {dataset_id}")
        dataset_fields = _fetch_collection(
            client,
            "/data-fields",
            {**filters, "dataset.id": dataset_id},
        )
        for field in dataset_fields:
            normalized = dict(field)
            normalized["dataset_id"] = _dataset_id(field, fallback=dataset_id)
            fields.append(normalized)
    if progress_fn:
        progress_fn("Fetching operators...")
    operators = _fetch_collection(client, "/operators", filters)
    return CatalogSnapshot(datasets=datasets, fields=fields, operators=operators)


def sync_catalog(
    client: BrainClient,
    store: CatalogStore,
    *,
    region: str = "USA",
    delay: int = 1,
    universe: str = "TOP3000",
    min_coverage: float,
    min_dataset_coverage: float = 0.0,
    dataset_ids: list[str] | None = None,
    resume: bool = False,
    progress_fn: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Incrementally sync catalog metadata into SQLite with optional resume support."""
    filters: dict[str, object] = {
        "instrumentType": "EQUITY",
        "region": region,
        "delay": delay,
        "universe": universe,
    }
    scope = f"{region}:{delay}:{universe}"
    requested_ids = {item.strip() for item in (dataset_ids or []) if item.strip()}
    resumed = store.load_incomplete_sync(scope) if resume else None
    if resumed is not None:
        datasets, completed_ids = resumed
        if progress_fn:
            progress_fn(
                f"Resuming {region} {universe} sync ({len(completed_ids)}/{len(datasets)} done)..."
            )
    elif requested_ids and store.has_scope(scope):
        datasets = _fetch_collection(client, "/data-sets", filters)
        completed_ids = set()
        if progress_fn:
            progress_fn(
                f"Updating {len(requested_ids)} dataset(s) for {region} {universe}..."
            )
    else:
        if progress_fn:
            progress_fn(f"Fetching datasets for {region} {universe} (delay={delay})...")
        datasets = _fetch_collection(client, "/data-sets", filters)
        store.start_sync(scope, datasets)
        completed_ids = set()
        if progress_fn:
            progress_fn(f"Found {len(datasets)} datasets. Syncing data fields...")

    for index, dataset in enumerate(datasets, start=1):
        dataset_id = _record_id(dataset, label="dataset")
        if dataset_id in completed_ids:
            continue
        if requested_ids and dataset_id not in requested_ids:
            continue
        ds_cov = _coverage_fraction(dataset.get("coverage"))
        if min_dataset_coverage > 0.0 and ds_cov is not None and ds_cov < min_dataset_coverage:
            continue
        if progress_fn:
            progress_fn(f"Syncing dataset {index}/{len(datasets)}: {dataset_id}")
        dataset_fields = _fetch_collection(
            client,
            "/data-fields",
            {**filters, "dataset.id": dataset_id},
        )
        normalized_fields = []
        for field in dataset_fields:
            normalized = dict(field)
            normalized["dataset_id"] = _dataset_id(field, fallback=dataset_id)
            normalized_fields.append(normalized)
        store.record_dataset_fields(dataset_id, normalized_fields, min_coverage=min_coverage)

    if progress_fn:
        progress_fn("Fetching operators...")
    operators = _fetch_collection(client, "/operators", filters)
    store.finish_sync(operators)
    return store.stats()


class CatalogStore:
    def __init__(self, path: Path = DEFAULT_DB_PATH) -> None:
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _ensure_schema(self, connection: sqlite3.Connection) -> None:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL DEFAULT '',
                subcategory TEXT NOT NULL DEFAULT '',
                description TEXT NOT NULL DEFAULT '',
                raw_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS fields (
                id TEXT PRIMARY KEY,
                dataset_id TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL DEFAULT '',
                subcategory TEXT NOT NULL DEFAULT '',
                data_type TEXT NOT NULL DEFAULT '',
                coverage REAL,
                description TEXT NOT NULL DEFAULT '',
                usage_count INTEGER,
                low_coverage INTEGER NOT NULL DEFAULT 0,
                underused INTEGER NOT NULL DEFAULT 0,
                raw_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_fields_dataset ON fields(dataset_id);
            CREATE INDEX IF NOT EXISTS idx_fields_coverage ON fields(coverage);
            CREATE TABLE IF NOT EXISTS operators (
                name TEXT PRIMARY KEY,
                category TEXT NOT NULL DEFAULT '',
                description TEXT NOT NULL DEFAULT '',
                raw_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sync_meta (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                scope TEXT NOT NULL,
                datasets_json TEXT NOT NULL,
                completed_datasets_json TEXT NOT NULL,
                complete INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS dataset_intelligence (
                dataset_id TEXT PRIMARY KEY,
                definition TEXT NOT NULL DEFAULT '',
                coverage REAL,
                publication_timing TEXT NOT NULL DEFAULT '',
                reporting_delay_days INTEGER,
                update_frequency TEXT NOT NULL DEFAULT '',
                historical_start_date TEXT NOT NULL DEFAULT '',
                regional_applicability TEXT NOT NULL DEFAULT '',
                missing_value_behavior TEXT NOT NULL DEFAULT '',
                distribution_notes TEXT NOT NULL DEFAULT '',
                revision_risk TEXT NOT NULL DEFAULT 'UNKNOWN',
                lookahead_bias_risk TEXT NOT NULL DEFAULT 'UNKNOWN',
                related_datasets_json TEXT NOT NULL DEFAULT '[]',
                previous_outcomes_json TEXT NOT NULL DEFAULT '[]',
                known_limitations TEXT NOT NULL DEFAULT '',
                metadata_source TEXT NOT NULL DEFAULT 'verified_catalog',
                updated_at TEXT NOT NULL DEFAULT ''
            );
            """
        )

    def _insert_datasets(
        self, connection: sqlite3.Connection, datasets: list[dict[str, Any]]
    ) -> None:
        for dataset in datasets:
            dataset_id = _record_id(dataset, label="dataset")
            connection.execute(
                "INSERT OR REPLACE INTO datasets VALUES (?, ?, ?, ?, ?, ?)",
                (
                    dataset_id,
                    str(dataset.get("name", "")),
                    _label(dataset.get("category")),
                    _label(dataset.get("subcategory")),
                    str(dataset.get("description", "")),
                    json.dumps(dataset, ensure_ascii=False, default=str),
                ),
            )

    def _insert_fields(
        self,
        connection: sqlite3.Connection,
        fields: list[dict[str, Any]],
        *,
        min_coverage: float,
    ) -> None:
        for field in fields:
            field_id = _record_id(field, label="data field")
            coverage = _coverage_fraction(field.get("coverage"))
            usage = _usage_count(field)
            connection.execute(
                "INSERT OR REPLACE INTO fields VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    field_id,
                    _dataset_id(field),
                    _label(field.get("category")),
                    _label(field.get("subcategory")),
                    str(field.get("type", field.get("data_type", ""))),
                    coverage,
                    str(field.get("description", "")),
                    usage,
                    int(coverage is not None and coverage < min_coverage),
                    0,
                    json.dumps(field, ensure_ascii=False, default=str),
                ),
            )

    def _insert_operators(
        self, connection: sqlite3.Connection, operators: list[dict[str, Any]]
    ) -> None:
        for operator in operators:
            name = operator.get("name", operator.get("id", operator.get("operator")))
            if name is None or str(name).strip() == "":
                raise CatalogError("BRAIN returned an operator without a name or ID.")
            connection.execute(
                "INSERT OR REPLACE INTO operators VALUES (?, ?, ?, ?)",
                (
                    str(name),
                    str(operator.get("category", "")),
                    str(operator.get("description", "")),
                    json.dumps(operator, ensure_ascii=False, default=str),
                ),
            )

    def _recompute_underused(self, connection: sqlite3.Connection) -> None:
        rows = connection.execute(
            "SELECT usage_count FROM fields WHERE usage_count IS NOT NULL"
        ).fetchall()
        usage_counts = [int(row[0]) for row in rows]
        if not usage_counts:
            connection.execute("UPDATE fields SET underused = 0")
            return
        median_usage = statistics.median(usage_counts)
        connection.execute(
            "UPDATE fields SET underused = CASE "
            "WHEN usage_count IS NOT NULL AND usage_count < ? THEN 1 ELSE 0 END",
            (median_usage,),
        )

    def has_scope(self, scope: str) -> bool:
        with self._connect() as connection:
            self._ensure_schema(connection)
            row = connection.execute("SELECT scope FROM sync_meta WHERE id = 1").fetchone()
        return bool(row and row["scope"] == scope)

    def load_incomplete_sync(self, scope: str) -> tuple[list[dict[str, Any]], set[str]] | None:
        with self._connect() as connection:
            self._ensure_schema(connection)
            row = connection.execute(
                "SELECT scope, datasets_json, completed_datasets_json, complete "
                "FROM sync_meta WHERE id = 1"
            ).fetchone()
        if not row or row["complete"] or row["scope"] != scope:
            return None
        try:
            datasets = json.loads(row["datasets_json"])
            completed = json.loads(row["completed_datasets_json"])
        except ValueError:
            return None
        if not isinstance(datasets, list) or not isinstance(completed, list):
            return None
        return datasets, {str(item) for item in completed}

    def start_sync(self, scope: str, datasets: list[dict[str, Any]]) -> None:
        with self._connect() as connection:
            self._ensure_schema(connection)
            connection.execute("DELETE FROM datasets")
            connection.execute("DELETE FROM fields")
            connection.execute("DELETE FROM operators")
            self._insert_datasets(connection, datasets)
            connection.execute(
                "INSERT OR REPLACE INTO sync_meta VALUES (1, ?, ?, '[]', 0)",
                (scope, json.dumps(datasets, ensure_ascii=False, default=str)),
            )

    def record_dataset_fields(
        self, dataset_id: str, fields: list[dict[str, Any]], *, min_coverage: float
    ) -> None:
        with self._connect() as connection:
            self._ensure_schema(connection)
            self._insert_fields(connection, fields, min_coverage=min_coverage)
            row = connection.execute(
                "SELECT completed_datasets_json FROM sync_meta WHERE id = 1"
            ).fetchone()
            completed = json.loads(row["completed_datasets_json"]) if row else []
            if dataset_id not in completed:
                completed.append(dataset_id)
            connection.execute(
                "UPDATE sync_meta SET completed_datasets_json = ? WHERE id = 1",
                (json.dumps(completed),),
            )

    def finish_sync(self, operators: list[dict[str, Any]]) -> None:
        with self._connect() as connection:
            self._ensure_schema(connection)
            connection.execute("DELETE FROM operators")
            self._insert_operators(connection, operators)
            self._recompute_underused(connection)
            connection.execute("UPDATE sync_meta SET complete = 1 WHERE id = 1")

    def replace(self, snapshot: CatalogSnapshot, *, min_coverage: float) -> None:
        with self._connect() as connection:
            self._ensure_schema(connection)
            connection.execute("DELETE FROM datasets")
            connection.execute("DELETE FROM fields")
            connection.execute("DELETE FROM operators")
            self._insert_datasets(connection, snapshot.datasets)
            self._insert_fields(connection, snapshot.fields, min_coverage=min_coverage)
            self._insert_operators(connection, snapshot.operators)
            self._recompute_underused(connection)
            connection.execute("DELETE FROM sync_meta")

    def stats(self) -> dict[str, int]:
        with self._connect() as connection:
            self._ensure_schema(connection)
            return {
                "datasets": connection.execute("SELECT COUNT(*) FROM datasets").fetchone()[0],
                "fields": connection.execute("SELECT COUNT(*) FROM fields").fetchone()[0],
                "operators": connection.execute("SELECT COUNT(*) FROM operators").fetchone()[0],
                "low_coverage_fields": connection.execute(
                    "SELECT COUNT(*) FROM fields WHERE low_coverage = 1"
                ).fetchone()[0],
                "underused_fields": connection.execute(
                    "SELECT COUNT(*) FROM fields WHERE underused = 1"
                ).fetchone()[0],
            }

    def search_fields(self, query: str, *, limit: int = 25) -> list[dict[str, Any]]:
        pattern = f"%{query}%"
        with self._connect() as connection:
            self._ensure_schema(connection)
            rows = connection.execute(
                """
                SELECT id, dataset_id, category, subcategory, data_type, coverage,
                       description, usage_count, low_coverage, underused
                FROM fields
                WHERE id LIKE ? OR dataset_id LIKE ? OR category LIKE ?
                   OR subcategory LIKE ? OR description LIKE ?
                ORDER BY low_coverage ASC, coverage DESC, id ASC
                LIMIT ?
                """,
                (pattern, pattern, pattern, pattern, pattern, limit),
            )
            return [dict(row) for row in rows]

    def search_operators(self, query: str = "", *, limit: int = 100) -> list[dict[str, Any]]:
        pattern = f"%{query}%"
        with self._connect() as connection:
            self._ensure_schema(connection)
            rows = connection.execute(
                """
                SELECT name, category, description, raw_json
                FROM operators
                WHERE name LIKE ? OR category LIKE ? OR description LIKE ?
                ORDER BY name
                LIMIT ?
                """,
                (pattern, pattern, pattern, limit),
            )
            results: list[dict[str, Any]] = []
            for row in rows:
                item: dict[str, Any] = {
                    "name": row["name"],
                    "category": row["category"],
                    "description": row["description"],
                }
                try:
                    raw = json.loads(row["raw_json"]) if row["raw_json"] else {}
                except ValueError:
                    raw = {}
                if isinstance(raw, dict):
                    definition = raw.get("definition")
                    if isinstance(definition, str) and definition.strip():
                        item["definition"] = definition.strip()
                    scope = raw.get("scope")
                    if isinstance(scope, list) and scope:
                        item["scope"] = [str(s) for s in scope]
                results.append(item)
            return results

    def dataset_categories(self, *, min_coverage: float = 0.70) -> list[dict[str, Any]]:
        """Summarize available datasets and well-covered fields per dataset category."""
        with self._connect() as connection:
            self._ensure_schema(connection)
            rows = connection.execute(
                """
                SELECT
                    COALESCE(
                        NULLIF(d.category, ''), NULLIF(f.category, ''), 'Uncategorized'
                    ) AS dataset_category,
                    COUNT(DISTINCT d.id) AS dataset_count,
                    COUNT(f.id) AS total_fields,
                    SUM(
                        CASE WHEN f.coverage IS NOT NULL AND f.coverage >= ?
                        AND f.data_type IN ('MATRIX', 'VECTOR') THEN 1 ELSE 0 END
                    ) AS usable_fields,
                    SUM(
                        CASE WHEN f.underused = 1 AND f.coverage IS NOT NULL
                        AND f.coverage >= ? THEN 1 ELSE 0 END
                    ) AS underused_usable_fields
                FROM datasets d
                LEFT JOIN fields f ON f.dataset_id = d.id
                GROUP BY dataset_category
                ORDER BY usable_fields DESC, dataset_category ASC
                """,
                (min_coverage, min_coverage),
            ).fetchall()
            return [dict(row) for row in rows]

    def search_fields_by_category(
        self,
        dataset_category: str,
        *,
        min_coverage: float = 0.70,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return usable fields in a dataset category, preferring underused & high coverage."""
        with self._connect() as connection:
            self._ensure_schema(connection)
            rows = connection.execute(
                """
                SELECT f.id, f.dataset_id, COALESCE(NULLIF(d.category, ''), f.category) AS category,
                       f.subcategory, f.data_type, f.coverage, f.description, f.usage_count,
                       f.low_coverage, f.underused
                FROM fields f
                LEFT JOIN datasets d ON f.dataset_id = d.id
                WHERE LOWER(COALESCE(NULLIF(d.category, ''), f.category)) = LOWER(?)
                  AND f.data_type IN ('MATRIX', 'VECTOR')
                  AND f.coverage IS NOT NULL
                  AND f.coverage >= ?
                ORDER BY f.underused DESC, f.coverage DESC, f.id ASC
                LIMIT ?
                """,
                (dataset_category, min_coverage, limit),
            ).fetchall()
            return [dict(row) for row in rows]

    def build_llm_context(
        self,
        theme: str,
        field_ids: list[str],
        *,
        used_field_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Build adapter input from catalog columns only; omit raw API payloads."""
        if not field_ids or len(field_ids) > 100:
            raise CatalogError("Select between 1 and 100 catalog field IDs for the LLM context.")
        if len(set(field_ids)) != len(field_ids):
            raise CatalogError("The selected field IDs contain duplicates.")
        placeholders = ",".join("?" for _ in field_ids)
        with self._connect() as connection:
            self._ensure_schema(connection)
            fields = connection.execute(
                f"""
                SELECT id, dataset_id, category, subcategory, data_type, coverage, description
                FROM fields WHERE id IN ({placeholders})
                """,
                field_ids,
            ).fetchall()
            found = {row["id"] for row in fields}
            missing = set(field_ids) - found
            if missing:
                raise CatalogError("Some selected field IDs are not in the local catalog.")
            operator_count = connection.execute("SELECT COUNT(*) FROM operators").fetchone()[0]
            if operator_count == 0:
                raise CatalogError("No operators are in the local catalog. Run catalog sync first.")
            if operator_count > 300:
                raise CatalogError(
                    "The catalog has more operators than the adapter context limit; "
                    "operator selection will be added after live catalog inspection."
                )
            operators = connection.execute(
                "SELECT name, description FROM operators ORDER BY name"
            ).fetchall()

        field_by_id = {row["id"]: row for row in fields}
        selected_fields = []
        for field_id in field_ids:
            row = field_by_id[field_id]
            selected_fields.append(
                {
                    "id": row["id"],
                    "dataset": row["dataset_id"],
                    "category": row["category"],
                    "subcategory": row["subcategory"],
                    "type": row["data_type"],
                    "coverage": row["coverage"],
                    "description": row["description"],
                }
            )
        return {
            "theme": theme,
            "catalog_fields": selected_fields,
            "operator_catalog": [dict(row) for row in operators],
            "used_field_ids": used_field_ids or [],
            "alpha_metrics": [],
            "journal_summaries": [],
        }

    def upsert_dataset_intelligence(
        self,
        dataset_id: str,
        *,
        definition: str = "",
        coverage: float | None = None,
        publication_timing: str = "",
        reporting_delay_days: int | None = None,
        update_frequency: str = "",
        historical_start_date: str = "",
        regional_applicability: str = "",
        missing_value_behavior: str = "",
        distribution_notes: str = "",
        revision_risk: str = "UNKNOWN",
        lookahead_bias_risk: str = "UNKNOWN",
        related_datasets: list[str] | None = None,
        previous_outcomes: list[dict[str, Any]] | None = None,
        known_limitations: str = "",
        metadata_source: str = "verified_catalog",
    ) -> None:
        """Persist verified dataset intelligence without fabricating unavailable fields."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as connection:
            self._ensure_schema(connection)
            connection.execute(
                """INSERT OR REPLACE INTO dataset_intelligence (
                    dataset_id, definition, coverage, publication_timing, reporting_delay_days,
                    update_frequency, historical_start_date, regional_applicability,
                    missing_value_behavior, distribution_notes, revision_risk,
                    lookahead_bias_risk, related_datasets_json, previous_outcomes_json,
                    known_limitations, metadata_source, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    dataset_id,
                    definition,
                    coverage,
                    publication_timing,
                    reporting_delay_days,
                    update_frequency,
                    historical_start_date,
                    regional_applicability,
                    missing_value_behavior,
                    distribution_notes,
                    revision_risk.upper(),
                    lookahead_bias_risk.upper(),
                    json.dumps(related_datasets or []),
                    json.dumps(previous_outcomes or []),
                    known_limitations,
                    metadata_source,
                    now,
                ),
            )

    def get_dataset_intelligence(self, dataset_id: str) -> dict[str, Any] | None:
        """Retrieve cached dataset intelligence or None if not yet recorded."""
        with self._connect() as connection:
            self._ensure_schema(connection)
            row = connection.execute(
                "SELECT * FROM dataset_intelligence WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["related_datasets"] = json.loads(data.pop("related_datasets_json", "[]"))
            data["previous_outcomes"] = json.loads(data.pop("previous_outcomes_json", "[]"))
            return data

    def is_dataset_intelligence_stale(
        self, dataset_id: str, *, max_age_hours: int = 168
    ) -> bool:
        """Return True if dataset intelligence is missing or older than max_age_hours."""
        info = self.get_dataset_intelligence(dataset_id)
        if info is None or not info.get("updated_at"):
            return True
        try:
            ts = datetime.fromisoformat(str(info["updated_at"]))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=UTC)
            return datetime.now(UTC) - ts > timedelta(hours=max_age_hours)
        except ValueError:
            return True

    def evaluate_dataset_suitability(
        self,
        dataset_id: str,
        *,
        hypothesis_horizon_days: int = 21,
        region: str = "USA",
        min_coverage: float = 0.70,
    ) -> dict[str, Any]:
        """Evaluate dataset suitability for a hypothesis; high coverage alone is insufficient."""
        info = self.get_dataset_intelligence(dataset_id)
        if info is None:
            return {
                "dataset_id": dataset_id,
                "suitable": False,
                "reasons": ["NO_VERIFIED_DATASET_INTELLIGENCE"],
                "metadata_status": "MISSING",
            }
        reasons: list[str] = []
        cov = info.get("coverage")
        if cov is None or float(cov) < min_coverage:
            reasons.append(f"COVERAGE_BELOW_MIN ({cov} < {min_coverage})")
        reg_app = str(info.get("regional_applicability") or "").upper()
        if reg_app and region.upper() not in reg_app and "GLOBAL" not in reg_app:
            reasons.append(f"REGION_MISMATCH ({region} not in {reg_app})")
        lookahead = str(info.get("lookahead_bias_risk") or "UNKNOWN").upper()
        if lookahead == "HIGH":
            reasons.append("HIGH_LOOKAHEAD_BIAS_RISK")
        rep_delay = info.get("reporting_delay_days")
        if rep_delay is not None and int(rep_delay) > hypothesis_horizon_days:
            reasons.append(
                f"REPORTING_DELAY_EXCEEDS_HORIZON ({rep_delay}d > {hypothesis_horizon_days}d)"
            )
        return {
            "dataset_id": dataset_id,
            "suitable": len(reasons) == 0,
            "reasons": reasons,
            "coverage": cov,
            "lookahead_bias_risk": lookahead,
            "revision_risk": info.get("revision_risk"),
            "reporting_delay_days": rep_delay,
            "metadata_status": "VERIFIED",
        }
