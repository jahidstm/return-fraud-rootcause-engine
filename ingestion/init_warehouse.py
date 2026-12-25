"""Initialize Neon PostgreSQL warehouse schemas and verify connectivity."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from typing import Any

import psycopg2
from dotenv import load_dotenv
from psycopg2 import sql

WAREHOUSE_SCHEMAS = ("raw", "staging", "intermediate", "marts", "snapshots")
DEFAULT_DB_URL_ENV_VAR = "NEON_DATABASE_URL"
SCHEMA_NAME_RE = re.compile(r"^[a-z_][a-z0-9_]*$")
PLACEHOLDER_MARKERS = ("ep-example", "replace-me")


def load_database_url(
    env_var: str = DEFAULT_DB_URL_ENV_VAR,
    *,
    load_env: bool = True,
) -> str:
    """Load and validate the PostgreSQL connection URI from environment variables."""
    if load_env:
        load_dotenv(override=False)
    url = os.getenv(env_var, "").strip()
    if not url:
        raise ValueError(f"Missing required connection string in environment variable '{env_var}'.")
    if not url.startswith(("postgres://", "postgresql://")):
        raise ValueError(
            f"Environment variable '{env_var}' must be a valid PostgreSQL connection URI."
        )
    lowered = url.lower()
    if any(marker in lowered for marker in PLACEHOLDER_MARKERS):
        raise ValueError(
            f"Environment variable '{env_var}' still contains template placeholder values."
        )
    return url


def _validate_schema_names(schemas: Sequence[str]) -> tuple[str, ...]:
    validated: list[str] = []
    for name in schemas:
        cleaned = name.strip().lower()
        if not SCHEMA_NAME_RE.match(cleaned):
            raise ValueError(f"Invalid PostgreSQL schema name: '{name}'.")
        validated.append(cleaned)
    return tuple(validated)


def initialize_schemas(
    database_url: str | None = None,
    schemas: Sequence[str] = WAREHOUSE_SCHEMAS,
    *,
    connect_timeout: int = 15,
) -> dict[str, Any]:
    """Create warehouse schemas idempotently in Neon PostgreSQL and verify they exist."""
    resolved_url = database_url if database_url is not None else load_database_url()
    target_schemas = _validate_schema_names(schemas)

    with psycopg2.connect(resolved_url, connect_timeout=connect_timeout) as conn:
        with conn.cursor() as cur:
            for schema in target_schemas:
                cur.execute(
                    sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema))
                )

            cur.execute("SELECT current_database(), current_setting('server_version')")
            db_name, server_version = cur.fetchone()

            cur.execute(
                """
                SELECT schema_name
                FROM information_schema.schemata
                WHERE schema_name = ANY(%s)
                ORDER BY schema_name
                """,
                (list(target_schemas),),
            )
            verified = [row[0] for row in cur.fetchall()]
        conn.commit()

    missing = sorted(set(target_schemas) - set(verified))
    if missing:
        raise RuntimeError(f"Warehouse schema verification failed; missing: {missing}")

    return {
        "database": db_name,
        "server_version": server_version,
        "schemas_verified": verified,
    }


def main() -> None:
    summary = initialize_schemas()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
