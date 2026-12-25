# Architecture Decision Records (ADR)

This document records the engineering decisions, trade-offs, and constraints behind the Multimodal Return Fraud & Quality Root-Cause Engine. Entries are added incrementally as each phase is built and verified.

---

## ADR-001: Neon PostgreSQL (Free Tier) as Primary Warehouse

- **Status:** Accepted (Phase 0 / Phase 2)
- **Context:** The analytics pipeline requires incremental merge loads (`dlt`), a `dbt Core` star schema, and historical supplier quality tracking via `dbt snapshot` (SCD Type 2) while staying strictly within €0/month without attaching a personal credit card.
- **Decision:** I chose **Neon PostgreSQL (Free Tier, AWS Europe Central 1 — Frankfurt)** over BigQuery Sandbox.
- **Trade-offs:**
  - *Why not BigQuery Sandbox:* BigQuery Sandbox blocks DML statements (`INSERT`, `UPDATE`, `MERGE`, `DELETE`) and automatically expires tables after 60 days unless billing is enabled. That prevents both `dlt` merge dispositions and `dbt snapshot` SCD Type 2 updates.
  - *Why Neon PostgreSQL:* Full PostgreSQL 18 DML support, EU region hosting (`eu-central-1`), native `dbt-postgres` and `dlt[postgres]` compatibility, and no credit card requirement.
  - *Limitations & Scaling Path:* Free-tier Neon computes cold-start in 2–4 seconds after idle periods and have a 0.5 GB storage ceiling. For 10x+ production scale, the same `dbt` SQL models and `dlt` resources can move to BigQuery (with billing alerts) or a dedicated PostgreSQL / Snowflake instance by swapping only the destination adapter and `profiles.yml`.

---

## ADR-002: DSGVO/GDPR Salted SHA-256 PII Anonymization Before Warehouse Landing

- **Status:** Accepted (Phase 1)
- **Context:** European retail return events contain customer identifiers (`user_id`) and potentially direct contact fields (`email`, `phone`, `customer_name`, `shipping_address`). Landing raw PII in an analytics warehouse creates unnecessary DSGVO/GDPR exposure.
- **Decision:** All customer identifiers are deterministically hashed with a secret environment salt (`PII_HASH_SALT`) via `SHA-256` (`ingestion/pii_anonymizer.py`) before contract validation and warehouse landing. Direct contact fields are dropped unconditionally.
- **Guardrails:**
  - `contracts/return_event_schema.py` enforces a 64-character lowercase hex pattern (`^[0-9a-f]{64}$`) on `user_id_hash`, so any unhashed raw `user_id` is rejected automatically.
  - Rejected payloads sent to `raw.dlq_rejected_events` pass through a sanitizer that replaces values of known PII keys (`email`, `phone`, `user_id`, `customer_name`, `shipping_address`) with `[REDACTED_PII]` before JSON serialization.
- **Trade-offs:** Deterministic salted hashing preserves joinability for serial-returner detection across orders and return claims without storing reversible customer identifiers. Rotating `PII_HASH_SALT` requires re-hashing historical keys if cross-period joins are needed.

---

## ADR-003: Idempotent `dlt` Merge Ingestion & Double-Execution Verification

- **Status:** Accepted & Verified (Phase 2)
- **Context:** Scheduled batch pipelines frequently retry after transient network errors or warehouse cold starts. Append-only ingestion duplicates rows on retries, corrupting EUR refund loss totals and supplier defect rates.
- **Decision:** `ingestion/load_to_warehouse.py` uses `dlt` with `write_disposition="merge"` keyed on each table's natural primary key (`products.parent_asin`, `orders.order_id`, `return_claims.return_id`, `dlq_rejected_events.dlq_id`). Every record is validated against Pydantic v2 contracts before loading; malformed records route to `raw.dlq_rejected_events` without aborting valid rows.
- **Verification (Phase 2.3 — Live Neon PostgreSQL `neondb`, Server `18.7`):**
  Running `run_warehouse_load()` twice back-to-back on an identical processed batch (`tests/test_warehouse_idempotency.py::test_double_execution_idempotency_live_neon`) confirmed exact row stability and zero duplicate primary keys:

| Table (`raw` schema) | Primary Key | Run 1 Rows | Run 2 Rows | Distinct PKs | Duplicate PKs |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `raw.products` | `parent_asin` | 6 | 6 | 6 | 0 |
| `raw.orders` | `order_id` | 13 | 13 | 13 | 0 |
| `raw.return_claims` | `return_id` | 6 | 6 | 6 | 0 |
| `raw.dlq_rejected_events` | `dlq_id` | 1 | 1 | 1 | 0 |

- **Trade-offs:** Merge writes execute a staging table load plus delete/insert upsert in PostgreSQL, which adds slight latency compared to raw `COPY` appends. At portfolio scale (5,000–20,000 rows), this overhead is a few seconds and eliminates duplicate-row bugs completely.

---

## ADR-004: Direct Hugging Face JSONL Streaming & MLflow Tracking Fallback

- **Status:** Accepted (Phase 1 / Phase 3 Prep)
- **Context:** Two external platform constraints surfaced during implementation:
  1. `McAuley-Lab/Amazon-Reviews-2023` exposes raw JSONL category files on Hugging Face Hub (`raw/review_categories/*.jsonl` and `raw/meta_categories/*.jsonl`), while newer `datasets` versions dropped legacy Python dataset loading scripts.
  2. DagsHub temporarily closed new user registrations during Phase 0 setup, preventing creation of a new free DagsHub MLflow tracking workspace.
- **Decisions:**
  1. `ingestion/extract_amazon_subset.py` streams raw JSONL lines directly from Hugging Face Hub over HTTP (`requests.get(..., stream=True)`) with optional `HF_TOKEN` bearer authentication. This avoids multi-gigabyte downloads and script-loader incompatibilities.
  2. For Phase 3 experiment tracking, if DagsHub remains unavailable, MLflow will log against a dedicated local SQLite or Neon PostgreSQL backend store, with evaluation metrics, threshold sweeps, and confusion matrix plots exported reproducibly into the repository.
