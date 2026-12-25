"""Unit and live double-execution idempotency tests for Neon PostgreSQL loading."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from ingestion.init_warehouse import load_database_url
from ingestion.load_to_warehouse import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_PROCESSED_DIR,
    TABLE_PRIMARY_KEYS,
    _build_merge_resources,
    _clean_dataframe_records,
    run_warehouse_load,
)


def _has_live_neon_config() -> bool:
    try:
        load_database_url()
        return True
    except ValueError:
        return False


def _has_local_batch_files() -> bool:
    required = (
        DEFAULT_CATALOG_PATH,
        DEFAULT_PROCESSED_DIR / "orders.parquet",
        DEFAULT_PROCESSED_DIR / "return_claims.parquet",
        DEFAULT_PROCESSED_DIR / "dlq_rejected_events.parquet",
    )
    return all(Path(path).exists() for path in required)


class TestWarehouseLoaderUnit:
    def test_load_database_url_rejects_missing_and_placeholders(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TEST_DB_URL", raising=False)
        with pytest.raises(ValueError, match="Missing required connection string"):
            load_database_url("TEST_DB_URL", load_env=False)

        monkeypatch.setenv("TEST_DB_URL", "mysql://user:pass@localhost/db")
        with pytest.raises(ValueError, match="valid PostgreSQL"):
            load_database_url("TEST_DB_URL", load_env=False)

        monkeypatch.setenv(
            "TEST_DB_URL",
            "postgresql://user:replace-me@ep-example.eu-central-1.aws.neon.tech/neondb",
        )
        with pytest.raises(ValueError, match="placeholder"):
            load_database_url("TEST_DB_URL", load_env=False)

    def test_clean_dataframe_records_normalizes_nan_to_none(self) -> None:
        df = pd.DataFrame(
            [
                {"parent_asin": "B0001", "rating_average": math.nan, "rating_count": 10},
                {"parent_asin": "B0002", "rating_average": 4.3, "rating_count": 25},
            ]
        )
        cleaned = _clean_dataframe_records(df)
        assert cleaned[0]["rating_average"] is None
        assert cleaned[1]["rating_average"] == 4.3
        assert isinstance(cleaned[0]["rating_count"], int)

    def test_build_merge_resources_sets_primary_keys_and_merge_disposition(self) -> None:
        batches = {
            "products": [{"parent_asin": "B0001"}],
            "orders": [{"order_id": "ord_1"}],
            "return_claims": [{"return_id": "ret_1"}],
            "dlq_rejected_events": [{"dlq_id": "dlq_1"}],
        }
        resources = _build_merge_resources(batches, TABLE_PRIMARY_KEYS)
        assert len(resources) == 4
        by_name = {res.name: res for res in resources}
        for table_name, pk_col in TABLE_PRIMARY_KEYS.items():
            assert by_name[table_name].write_disposition == "merge"
            schema = by_name[table_name].compute_table_schema()
            assert schema["columns"][pk_col]["primary_key"] is True


@pytest.mark.skipif(
    not (_has_live_neon_config() and _has_local_batch_files()),
    reason="Requires configured NEON_DATABASE_URL and local processed Parquet batch.",
)
def test_double_execution_idempotency_live_neon() -> None:
    """Loading an identical batch twice must produce identical counts and zero duplicate PKs."""
    first_run = run_warehouse_load()
    second_run = run_warehouse_load()

    first_stats = first_run["warehouse_stats"]
    second_stats = second_run["warehouse_stats"]

    assert first_stats == second_stats
    for table_name in TABLE_PRIMARY_KEYS:
        stats = second_stats[table_name]
        assert stats["row_count"] > 0, f"{table_name} should contain loaded rows"
        assert stats["row_count"] == stats["distinct_pk_count"]
        assert stats["duplicate_pk_count"] == 0
