"""Idempotent dlt loader for Neon PostgreSQL raw tables and DLQ events."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import dlt
import pandas as pd
import psycopg2
from psycopg2 import sql

from contracts.return_event_schema import (
    DLQRejectedEvent,
    OrderEvent,
    ProductCatalogRecord,
    ReturnClaimEvent,
    validate_records,
)
from ingestion.init_warehouse import initialize_schemas, load_database_url

DEFAULT_PIPELINE_NAME = "return_fraud_raw_loader"
DEFAULT_DATASET_NAME = "raw"
DEFAULT_CATALOG_PATH = Path("data/interim/amazon_catalog_subset.parquet")
DEFAULT_PROCESSED_DIR = Path("data/processed")

TABLE_PRIMARY_KEYS: dict[str, str] = {
    "products": "parent_asin",
    "orders": "order_id",
    "return_claims": "return_id",
    "dlq_rejected_events": "dlq_id",
}


def _normalize_scalar(value: Any) -> Any:
    """Convert pandas/NumPy NaN or NaT sentinels to None for clean JSON/SQL typing."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _clean_dataframe_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a DataFrame into JSON-safe dictionaries with nulls normalized."""
    if df.empty:
        return []
    return [
        {str(key): _normalize_scalar(val) for key, val in row.items()}
        for row in df.to_dict(orient="records")
    ]


def _read_parquet_records(path: Path) -> list[dict[str, Any]]:
    """Load records from a Parquet file if it exists."""
    if not path.exists():
        return []
    return _clean_dataframe_records(pd.read_parquet(path))


def query_warehouse_table_stats(
    database_url: str | None = None,
    *,
    schema: str = DEFAULT_DATASET_NAME,
    table_primary_keys: Mapping[str, str] = TABLE_PRIMARY_KEYS,
    connect_timeout: int = 15,
) -> dict[str, dict[str, int]]:
    """Query row counts and primary-key uniqueness for loaded warehouse tables."""
    resolved_url = database_url if database_url is not None else load_database_url()
    stats: dict[str, dict[str, int]] = {}

    with psycopg2.connect(resolved_url, connect_timeout=connect_timeout) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = %s
                """,
                (schema,),
            )
            existing_tables = {row[0] for row in cur.fetchall()}

            for table_name, pk_col in table_primary_keys.items():
                if table_name not in existing_tables:
                    stats[table_name] = {
                        "row_count": 0,
                        "distinct_pk_count": 0,
                        "duplicate_pk_count": 0,
                    }
                    continue

                cur.execute(
                    sql.SQL("SELECT COUNT(*), COUNT(DISTINCT {}) FROM {}.{}").format(
                        sql.Identifier(pk_col),
                        sql.Identifier(schema),
                        sql.Identifier(table_name),
                    )
                )
                row_count, distinct_pk_count = cur.fetchone()
                stats[table_name] = {
                    "row_count": int(row_count),
                    "distinct_pk_count": int(distinct_pk_count),
                    "duplicate_pk_count": int(row_count - distinct_pk_count),
                }

    return stats


def _build_merge_resources(
    table_batches: Mapping[str, list[dict[str, Any]]],
    table_primary_keys: Mapping[str, str],
) -> list[Any]:
    """Create dlt merge resources keyed by each table's primary key."""
    resources: list[Any] = []
    for table_name, records in table_batches.items():
        if not records:
            continue
        pk_col = table_primary_keys[table_name]
        resources.append(
            dlt.resource(
                records,
                name=table_name,
                write_disposition="merge",
                primary_key=pk_col,
            )
        )
    return resources


def load_records_to_warehouse(
    *,
    products: Sequence[Mapping[str, Any]] = (),
    orders: Sequence[Mapping[str, Any]] = (),
    return_claims: Sequence[Mapping[str, Any]] = (),
    dlq_events: Sequence[Mapping[str, Any]] = (),
    database_url: str | None = None,
    pipeline_name: str = DEFAULT_PIPELINE_NAME,
    dataset_name: str = DEFAULT_DATASET_NAME,
    validate_contracts: bool = True,
) -> dict[str, Any]:
    """Validate and idempotently merge raw domain tables and DLQ events into Neon PostgreSQL."""
    resolved_url = database_url if database_url is not None else load_database_url()
    initialize_schemas(database_url=resolved_url)

    extra_dlq: list[DLQRejectedEvent] = []
    if validate_contracts:
        valid_products, dlq_products = validate_records(
            products, ProductCatalogRecord, "products"
        )
        valid_orders, dlq_orders = validate_records(orders, OrderEvent, "orders")
        valid_returns, dlq_returns = validate_records(
            return_claims, ReturnClaimEvent, "return_claims"
        )
        valid_dlq = [DLQRejectedEvent.model_validate(row) for row in dlq_events]
        extra_dlq = [*dlq_products, *dlq_orders, *dlq_returns]

        table_batches = {
            "products": [row.model_dump(mode="json") for row in valid_products],
            "orders": [row.model_dump(mode="json") for row in valid_orders],
            "return_claims": [row.model_dump(mode="json") for row in valid_returns],
            "dlq_rejected_events": [
                row.model_dump(mode="json") for row in [*valid_dlq, *extra_dlq]
            ],
        }
    else:
        table_batches = {
            "products": [dict(row) for row in products],
            "orders": [dict(row) for row in orders],
            "return_claims": [dict(row) for row in return_claims],
            "dlq_rejected_events": [dict(row) for row in dlq_events],
        }

    resources = _build_merge_resources(table_batches, TABLE_PRIMARY_KEYS)
    loaded_packages = 0
    if resources:
        pipeline = dlt.pipeline(
            pipeline_name=pipeline_name,
            destination=dlt.destinations.postgres(credentials=resolved_url),
            dataset_name=dataset_name,
        )
        load_info = pipeline.run(resources)
        load_info.raise_on_failed_jobs()
        loaded_packages = len(load_info.loads_ids)

    table_stats = query_warehouse_table_stats(
        database_url=resolved_url,
        schema=dataset_name,
    )
    return {
        "pipeline_name": pipeline_name,
        "dataset_name": dataset_name,
        "loaded_packages": loaded_packages,
        "input_counts": {name: len(rows) for name, rows in table_batches.items()},
        "validation_dlq_added": len(extra_dlq),
        "warehouse_stats": table_stats,
    }


def run_warehouse_load(
    *,
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    database_url: str | None = None,
    pipeline_name: str = DEFAULT_PIPELINE_NAME,
    dataset_name: str = DEFAULT_DATASET_NAME,
) -> dict[str, Any]:
    """Read local Parquet outputs and merge them idempotently into Neon PostgreSQL."""
    products = _read_parquet_records(catalog_path)
    orders = _read_parquet_records(processed_dir / "orders.parquet")
    return_claims = _read_parquet_records(processed_dir / "return_claims.parquet")
    dlq_events = _read_parquet_records(processed_dir / "dlq_rejected_events.parquet")

    return load_records_to_warehouse(
        products=products,
        orders=orders,
        return_claims=return_claims,
        dlq_events=dlq_events,
        database_url=database_url,
        pipeline_name=pipeline_name,
        dataset_name=dataset_name,
        validate_contracts=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load validated products, orders, return claims, and DLQ events into Neon."
    )
    parser.add_argument("--catalog-path", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--pipeline-name", default=DEFAULT_PIPELINE_NAME)
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    args = parser.parse_args()

    summary = run_warehouse_load(
        catalog_path=args.catalog_path,
        processed_dir=args.processed_dir,
        pipeline_name=args.pipeline_name,
        dataset_name=args.dataset_name,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
