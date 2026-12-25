import pytest

from brainlab.catalog import (
    CatalogSnapshot,
    CatalogStore,
    _fetch_collection,
    fetch_catalog,
    load_coverage_threshold,
    sync_catalog,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


class FakeCatalogClient:
    def __init__(self):
        self.calls = []

    def request(self, method, path, **kwargs):
        self.calls.append((method, path, kwargs))
        if path == "/data-sets":
            return FakeResponse({"count": 1, "results": [{"id": "ds1", "name": "Demo"}]})
        if path == "/data-fields":
            return FakeResponse(
                {
                    "count": 2,
                    "results": [
                        {
                            "id": "field_low",
                            "coverage": 0.69,
                            "usage_count": 1,
                            "description": "Low coverage field",
                        },
                        {
                            "id": "field_ok",
                            "coverage": 82,
                            "usageCount": 9,
                            "description": "Well covered field",
                        },
                    ],
                }
            )
        if path == "/operators":
            return FakeResponse(
                {"results": [{"name": "rank", "description": "Cross-sectional rank"}]}
            )
        raise AssertionError(f"Unexpected catalog path: {path}")


def test_fetch_catalog_uses_filters_and_dataset_id():
    client = FakeCatalogClient()

    snapshot = fetch_catalog(client)

    assert [row["id"] for row in snapshot.datasets] == ["ds1"]
    assert len(snapshot.fields) == 2
    assert snapshot.fields[0]["dataset_id"] == "ds1"
    dataset_query = client.calls[0][2]["params"]
    assert dataset_query == {
        "instrumentType": "EQUITY",
        "region": "USA",
        "delay": 1,
        "universe": "TOP3000",
        "limit": 50,
        "offset": 0,
    }
    field_query = client.calls[1][2]["params"]
    assert field_query["dataset.id"] == "ds1"


def test_pagination_follows_offset_until_short_page():
    first_page = [{"id": str(index)} for index in range(50)]
    client = FakeCatalogClient()
    responses = [FakeResponse({"results": first_page}), FakeResponse({"results": [{"id": "50"}]})]
    calls = []

    def request(method, path, **kwargs):
        calls.append((method, path, kwargs))
        return responses.pop(0)

    client.request = request

    rows = _fetch_collection(client, "/data-sets", {})

    assert len(rows) == 51
    assert [call[2]["params"]["offset"] for call in calls] == [0, 50]


def test_unpaginated_list_stops_after_single_request():
    client = FakeCatalogClient()
    operators = [{"name": f"op_{index}"} for index in range(85)]
    calls = []

    def request(method, path, **kwargs):
        calls.append((method, path, kwargs))
        return FakeResponse(operators)

    client.request = request

    rows = _fetch_collection(client, "/operators", {})

    assert len(rows) == 85
    assert len(calls) == 1


def test_pagination_follows_api_next_link():
    client = FakeCatalogClient()
    calls = []
    responses = [
        FakeResponse({"results": [{"id": "first"}], "next": "/data-sets?offset=1"}),
        FakeResponse({"results": [{"id": "second"}], "next": None}),
    ]

    def request(method, path, **kwargs):
        calls.append((method, path, kwargs))
        return responses.pop(0)

    client.request = request

    rows = _fetch_collection(client, "/data-sets", {})

    assert [row["id"] for row in rows] == ["first", "second"]
    assert calls[1][1] == "/data-sets?offset=1"


def test_catalog_store_flags_coverage_and_relative_underuse(tmp_path):
    store = CatalogStore(tmp_path / "catalog.sqlite3")
    snapshot = CatalogSnapshot(
        datasets=[{"id": "ds1", "name": "Demo"}],
        fields=[
            {
                "id": "field_low",
                "dataset_id": "ds1",
                "coverage": 0.69,
                "usage_count": 1,
                "description": "Low coverage field",
            },
            {
                "id": "field_ok",
                "dataset_id": "ds1",
                "coverage": 82,
                "usageCount": 9,
                "description": "Well covered field",
            },
        ],
        operators=[{"name": "rank", "description": "Cross-sectional rank"}],
    )

    store.replace(snapshot, min_coverage=load_coverage_threshold())

    assert store.stats() == {
        "datasets": 1,
        "fields": 2,
        "operators": 1,
        "low_coverage_fields": 1,
        "underused_fields": 1,
    }
    assert store.search_fields("field_low")[0]["coverage"] == 0.69
    assert store.search_operators("rank")[0]["name"] == "rank"


def test_build_llm_context_uses_selected_sanitized_columns(tmp_path):
    store = CatalogStore(tmp_path / "catalog.sqlite3")
    store.replace(
        CatalogSnapshot(
            datasets=[{"id": "ds1"}],
            fields=[
                {
                    "id": "field_ok",
                    "dataset_id": "ds1",
                    "category": "fundamental",
                    "subcategory": "quality",
                    "type": "MATRIX",
                    "coverage": 0.82,
                    "description": "Catalog metadata only",
                    "raw_value": 12345,
                }
            ],
            operators=[{"name": "rank", "description": "Catalog operator"}],
        ),
        min_coverage=0.70,
    )

    context = store.build_llm_context("test theme", ["field_ok"])

    assert context["catalog_fields"] == [
        {
            "id": "field_ok",
            "dataset": "ds1",
            "category": "fundamental",
            "subcategory": "quality",
            "type": "MATRIX",
            "coverage": 0.82,
            "description": "Catalog metadata only",
        }
    ]
    assert "raw_value" not in str(context)
    assert context["operator_catalog"] == [{"name": "rank", "description": "Catalog operator"}]


def test_sync_catalog_resumes_from_completed_datasets(tmp_path):
    store = CatalogStore(tmp_path / "catalog.sqlite3")
    fail_second = True
    fetched_datasets: list[str] = []

    class ResumableClient:
        def request(self, method, path, **kwargs):
            params = kwargs.get("params", {})
            if path == "/data-sets":
                return FakeResponse({"count": 2, "results": [{"id": "ds1"}, {"id": "ds2"}]})
            if path == "/data-fields":
                ds_id = params["dataset.id"]
                fetched_datasets.append(ds_id)
                if ds_id == "ds2" and fail_second:
                    raise RuntimeError("transient interruption")
                return FakeResponse(
                    {
                        "count": 1,
                        "results": [
                            {
                                "id": f"{ds_id}_f1",
                                "coverage": 0.9,
                                "userCount": 5 if ds_id == "ds1" else 20,
                                "category": {"id": "cat", "name": "Category"},
                            }
                        ],
                    }
                )
            if path == "/operators":
                return FakeResponse([{"name": "rank", "description": "Rank"}])
            raise AssertionError(f"Unexpected path: {path}")

    client = ResumableClient()
    with pytest.raises(RuntimeError, match="transient interruption"):
        sync_catalog(client, store, min_coverage=0.70, resume=False)

    assert fetched_datasets == ["ds1", "ds2"]
    assert store.stats()["fields"] == 1

    fail_second = False
    fetched_datasets.clear()
    stats = sync_catalog(client, store, min_coverage=0.70, resume=True)

    assert fetched_datasets == ["ds2"]
    assert stats == {
        "datasets": 2,
        "fields": 2,
        "operators": 1,
        "low_coverage_fields": 0,
        "underused_fields": 1,
    }


def test_sync_catalog_respects_min_dataset_coverage_and_dataset_filter(tmp_path):
    store = CatalogStore(tmp_path / "filtered_catalog.sqlite3")
    fetched_datasets: list[str] = []

    class FilteredClient:
        def request(self, method, path, **kwargs):
            params = kwargs.get("params", {})
            if path == "/data-sets":
                return FakeResponse(
                    {
                        "count": 3,
                        "results": [
                            {"id": "ds_low", "coverage": 0.45},
                            {"id": "ds_hi_a", "coverage": 0.85},
                            {"id": "ds_hi_b", "coverage": 0.92},
                        ],
                    }
                )
            if path == "/data-fields":
                ds_id = params["dataset.id"]
                fetched_datasets.append(ds_id)
                return FakeResponse(
                    {"count": 1, "results": [{"id": f"{ds_id}_f1", "coverage": 0.9}]}
                )
            if path == "/operators":
                return FakeResponse([{"name": "rank", "description": "Rank"}])
            raise AssertionError(f"Unexpected path: {path}")

    stats = sync_catalog(
        FilteredClient(),
        store,
        min_coverage=0.70,
        min_dataset_coverage=0.70,
        dataset_ids=["ds_hi_b", "ds_low"],
    )
    assert fetched_datasets == ["ds_hi_b"]
    assert stats["datasets"] == 3
    assert stats["fields"] == 1
