"""Unit tests for Pydantic v2 contracts, DLQ routing, DSGVO hashing, and simulation."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from contracts.return_event_schema import (
    OrderEvent,
    ProductCatalogRecord,
    ReturnClaimEvent,
    validate_records,
)
from ingestion.extract_amazon_subset import (
    build_hf_urls,
    extract_image_url,
    extract_matching_metadata,
    extract_review_candidates,
    join_reviews_with_catalog,
    parse_price_eur,
)
from ingestion.pii_anonymizer import (
    anonymize_batch,
    anonymize_record,
    hash_pii_value,
    load_pii_salt,
)
from ingestion.simulate_returns_fraud import run_simulation, simulate_orders_and_returns

TEST_SALT = "test_salt_9f8e7d6c5b4a3210fedcba9876543210"


def _sample_return_claim(user_hash: str) -> dict[str, object]:
    now = datetime.now(UTC)
    return {
        "return_id": "ret_0001",
        "order_id": "ord_0001",
        "user_id_hash": user_hash,
        "parent_asin": "B012345678",
        "supplier_id": "sup_a1b2c3d4e5",
        "order_timestamp": (now - timedelta(days=10)).isoformat(),
        "return_timestamp": (now - timedelta(days=2)).isoformat(),
        "unit_price_eur": 59.90,
        "refund_amount_eur": 59.90,
        "return_reason": "damaged",
        "claim_text": "Zipper tore open on first try.",
        "review_rating": 2,
        "catalog_image_url": "https://m.media-amazon.com/images/I/catalog.jpg",
        "customer_image_url": "https://m.media-amazon.com/images/I/customer.jpg",
        "is_synthetic_fraud": False,
        "fraud_scenario": "none",
    }


def _sample_reviews(n: int = 200) -> list[dict[str, object]]:
    return [
        {
            "parent_asin": f"B01234{idx:04d}",
            "user_id": f"AMZ_USER_{idx:04d}",
            "review_rating": 1 + (idx % 3),
            "review_timestamp": "2024-09-12T14:30:00+00:00",
            "claim_text": "Fabric felt thinner than expected and seam came loose.",
            "customer_image_url": f"https://m.media-amazon.com/images/I/cust_{idx}.jpg",
            "catalog_image_url": f"https://m.media-amazon.com/images/I/cat_{idx}.jpg",
            "supplier_id": f"sup_{idx % 8:03d}",
            "unit_price_eur": round(18.0 + (idx % 60) * 2.25, 2),
        }
        for idx in range(n)
    ]


class TestPiiAnonymizer:
    def test_deterministic_case_insensitive_salted_hash(self) -> None:
        h1 = hash_pii_value("  User_ABC_123 ", salt=TEST_SALT)
        h2 = hash_pii_value("user_abc_123", salt=TEST_SALT)
        h_other_salt = hash_pii_value("user_abc_123", salt="different_salt_0123456789abcdef")

        assert h1 == h2
        assert len(h1) == 64
        assert all(ch in "0123456789abcdef" for ch in h1)
        assert h1 != h_other_salt

    def test_rejects_missing_short_or_placeholder_salt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TEST_EMPTY_SALT", raising=False)
        with pytest.raises(ValueError, match="Missing required PII salt"):
            load_pii_salt("TEST_EMPTY_SALT", load_env=False)

        monkeypatch.setenv("TEST_SHORT_SALT", "too_short")
        with pytest.raises(ValueError, match="at least 16 characters"):
            load_pii_salt("TEST_SHORT_SALT", load_env=False)

        monkeypatch.setenv("TEST_TEMPLATE_SALT", "replace-with-64-char-hex-salt")
        with pytest.raises(ValueError, match="placeholder"):
            load_pii_salt("TEST_TEMPLATE_SALT", load_env=False)

    def test_anonymize_record_and_batch_strip_raw_pii(self) -> None:
        raw_rows = [
            {
                "order_id": "ord_1001",
                "user_id": "Customer_01",
                "email": "max.mustermann@example.de",
                "phone": "+49-30-123456",
                "customer_name": "Max Mustermann",
                "shipping_address": "Berlin 10115",
            },
            {
                "order_id": "ord_1002",
                "user_id": "   ",
                "email": "blank.user@example.de",
            },
        ]

        anonymized = anonymize_batch(raw_rows, salt=TEST_SALT)
        assert anonymized[0]["user_id_hash"] == hash_pii_value("Customer_01", salt=TEST_SALT)
        for pii_key in ("user_id", "email", "phone", "customer_name", "shipping_address"):
            assert pii_key not in anonymized[0]

        assert anonymized[1]["user_id_hash"] is None
        assert "user_id" not in anonymized[1]

        single = anonymize_record({"user_id": "Customer_01"}, salt=TEST_SALT)
        assert single["user_id_hash"] == anonymized[0]["user_id_hash"]


class TestContractsAndDLQ:
    def test_valid_product_and_order_contracts(self) -> None:
        user_hash = hash_pii_value("buyer_99", salt=TEST_SALT)
        product = ProductCatalogRecord.model_validate(
            {
                "parent_asin": "B09XYZ1234",
                "product_title": "Waterproof Winter Jacket",
                "category": "Amazon_Fashion",
                "supplier_id": "sup_00112233",
                "supplier_name": "NordTextil GmbH",
                "unit_price_eur": 89.95,
                "catalog_image_url": "https://m.media-amazon.com/images/I/jacket.jpg",
                "rating_average": 4.2,
                "rating_count": 140,
            }
        )
        assert product.unit_price_eur == 89.95

        order = OrderEvent.model_validate(
            {
                "order_id": "ord_9001",
                "user_id_hash": user_hash,
                "parent_asin": "B09XYZ1234",
                "supplier_id": "sup_00112233",
                "order_timestamp": "2025-02-10T09:15:00+00:00",
                "quantity": 2,
                "unit_price_eur": 89.95,
                "order_total_eur": 179.90,
                "currency": "EUR",
                "country_code": "DE",
            }
        )
        assert order.order_total_eur == 179.90

    def test_malformed_returns_routed_to_dlq_without_crash_and_pii_redacted(self) -> None:
        user_hash = hash_pii_value("buyer_42", salt=TEST_SALT)
        good = _sample_return_claim(user_hash)
        order_dt = datetime.fromisoformat(str(good["order_timestamp"]))

        malformed_batch = [
            good,
            {**good, "return_id": "bad_price", "unit_price_eur": -5.0, "email": "pii@example.de"},
            {**good, "return_id": "bad_url", "customer_image_url": "ftp://invalid-scheme"},
            {
                **good,
                "return_id": "bad_ts",
                "return_timestamp": (order_dt - timedelta(days=3)).isoformat(),
            },
            {**good, "return_id": "bad_rating", "review_rating": 6},
            {**good, "return_id": "bad_refund", "refund_amount_eur": 99.99},
            {**good, "return_id": "bad_user", "user_id_hash": "plain_user_id", "user_id": "u_raw"},
            {
                **good,
                "return_id": "bad_scenario",
                "is_synthetic_fraud": True,
                "fraud_scenario": "none",
            },
        ]

        valid, dlq = validate_records(malformed_batch, ReturnClaimEvent, "return_claims")
        assert len(valid) == 1
        assert len(dlq) == 7

        price_dlq = dlq[0]
        assert price_dlq.source_table == "return_claims"
        assert price_dlq.error_count >= 1
        raw_payload = json.loads(price_dlq.raw_payload_json)
        assert raw_payload["email"] == "[REDACTED_PII]"

        user_dlq = dlq[5]
        assert json.loads(user_dlq.raw_payload_json)["user_id"] == "[REDACTED_PII]"

        dumped = price_dlq.model_dump(mode="json")
        assert isinstance(dumped["rejected_at"], str)
        assert json.loads(dumped["error_details_json"])


class TestExtractionHelpers:
    def test_hf_urls_and_image_price_helpers(self) -> None:
        review_url, meta_url = build_hf_urls("Amazon_Fashion")
        assert review_url.endswith("/review_categories/Amazon_Fashion.jsonl")
        assert meta_url.endswith("/meta_categories/meta_Amazon_Fashion.jsonl")

        with pytest.raises(ValueError, match="Unsupported category"):
            build_hf_urls("Invalid_Category")

        url = extract_image_url(
            [{"thumb": "https://img/t.jpg", "hi_res": "https://img/hi.jpg"}]
        )
        assert url == "https://img/hi.jpg"
        assert extract_image_url([]) is None

        parsed_eur, imputed = parse_price_eur("$100.00", "B012345678", "Amazon_Fashion")
        assert parsed_eur == 92.0 and imputed is False

        imp_a, flag_a = parse_price_eur(None, "B012345678", "Amazon_Fashion")
        imp_b, flag_b = parse_price_eur(None, "B012345678", "Amazon_Fashion")
        assert flag_a is True and flag_b is True
        assert imp_a == imp_b and 15.0 <= imp_a <= 120.0

    def test_stream_filter_and_catalog_join(self) -> None:
        mock_reviews = [
            {
                "rating": 5.0,
                "title": "Great",
                "text": "Loved it",
                "images": [{"large_image_url": "https://img/r5.jpg"}],
                "parent_asin": "B000000001",
                "user_id": "U1",
                "timestamp": 1700000000000,
            },
            {
                "rating": 2.0,
                "title": "Broken",
                "text": "Arrived cracked",
                "images": [{"large_image_url": "https://img/r2.jpg"}],
                "parent_asin": "B000000002",
                "user_id": "U2",
                "timestamp": 1700000100000,
            },
        ]
        candidates = extract_review_candidates(mock_reviews, max_rating=3.0, target_samples=10)
        assert len(candidates) == 1
        assert candidates[0]["parent_asin"] == "B000000002"

        mock_meta = [
            {
                "parent_asin": "B000000002",
                "title": "Leather Belt",
                "store": "BerlinGoods",
                "price": 40.0,
                "average_rating": 3.8,
                "rating_number": 45,
                "images": [{"large": "https://img/cat2.jpg"}],
            }
        ]
        catalog = extract_matching_metadata(
            mock_meta, {"B000000002"}, category="Amazon_Fashion"
        )
        joined, catalog_records = join_reviews_with_catalog(candidates, catalog)
        assert len(joined) == 1
        assert len(catalog_records) == 1
        valid_catalog, dlq_catalog = validate_records(
            catalog_records, ProductCatalogRecord, "products"
        )
        assert len(valid_catalog) == 1 and len(dlq_catalog) == 0


class TestFraudSimulation:
    def test_fraud_rate_bounds_scenarios_and_dlq_routing(self) -> None:
        reviews = _sample_reviews(200)
        result = simulate_orders_and_returns(
            reviews,
            salt=TEST_SALT,
            seed=42,
            fraud_rate=0.07,
            hard_negative_rate=0.05,
            malformed_rate=0.025,
        )

        summary = result.summary
        assert 0.06 <= summary["actual_fraud_rate"] <= 0.08
        assert summary["valid_returns"] == 200
        assert summary["valid_orders"] > summary["valid_returns"]
        assert summary["dlq_rejected"] == 5

        scenarios = set(summary["scenario_counts"])
        assert {
            "none",
            "wrong_item_swap",
            "text_image_contradiction",
            "serial_returner",
            "hard_negative",
        }.issubset(scenarios)

        for claim in result.return_claims:
            assert len(claim.user_id_hash) == 64

    def test_rejects_out_of_bounds_fraud_rate(self) -> None:
        with pytest.raises(ValueError, match="between 0.06 and 0.08"):
            simulate_orders_and_returns(_sample_reviews(20), salt=TEST_SALT, fraud_rate=0.15)

    def test_run_simulation_persists_parquets_and_dlq(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PII_HASH_SALT", TEST_SALT)
        input_path = tmp_path / "reviews.parquet"
        out_dir = tmp_path / "out"
        pd.DataFrame(_sample_reviews(60)).to_parquet(input_path, index=False)

        summary = run_simulation(
            input_reviews_path=input_path,
            output_dir=out_dir,
            seed=7,
            fraud_rate=0.07,
            malformed_rate=0.05,
        )

        assert 0.06 <= summary["actual_fraud_rate"] <= 0.08
        assert summary["dlq_rejected"] == 3
        assert len(pd.read_parquet(out_dir / "orders.parquet")) == summary["valid_orders"]
        assert len(pd.read_parquet(out_dir / "return_claims.parquet")) == 60
        assert len(pd.read_parquet(out_dir / "dlq_rejected_events.parquet")) == 3
