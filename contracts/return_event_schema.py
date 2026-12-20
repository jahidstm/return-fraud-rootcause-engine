"""Strict Pydantic v2 data contracts and DLQ routing for return events."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import uuid4

from pydantic import (
    AnyHttpUrl,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

ReturnReason = Literal[
    "damaged",
    "wrong_item",
    "size_fit",
    "quality_defect",
    "not_as_described",
    "changed_mind",
]
FraudScenario = Literal[
    "none",
    "wrong_item_swap",
    "text_image_contradiction",
    "serial_returner",
    "hard_negative",
]
CurrencyCode = Literal["EUR"]

SHA256_HEX_PATTERN = r"^[0-9a-f]{64}$"
PII_REDACT_KEYS = frozenset(
    {"user_id", "raw_user_id", "email", "phone", "customer_name", "shipping_address"}
)
MIN_VALID_TIMESTAMP = datetime(2015, 1, 1, tzinfo=UTC)


def _validate_timestamp_bounds(ts: datetime) -> datetime:
    """Ensure event timestamps fall within realistic historical and clock bounds."""
    max_ts = datetime.now(UTC) + timedelta(days=1)
    if ts < MIN_VALID_TIMESTAMP or ts > max_ts:
        raise ValueError(
            f"timestamp must be between {MIN_VALID_TIMESTAMP.isoformat()} and {max_ts.isoformat()}"
        )
    return ts


def _sanitize_payload(raw_record: Mapping[str, Any]) -> dict[str, Any]:
    """Redact raw PII keys before persisting rejected records to the DLQ."""
    sanitized: dict[str, Any] = {}
    for key, value in raw_record.items():
        if str(key).strip().lower() in PII_REDACT_KEYS:
            sanitized[str(key)] = "[REDACTED_PII]"
        else:
            sanitized[str(key)] = value
    return sanitized


class _StrictBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ProductCatalogRecord(_StrictBaseModel):
    """Official product catalog metadata joined by parent_asin."""

    parent_asin: str = Field(min_length=5, max_length=32)
    product_title: str = Field(min_length=1, max_length=500)
    category: str = Field(min_length=1, max_length=120)
    supplier_id: str = Field(min_length=3, max_length=64)
    supplier_name: str = Field(min_length=1, max_length=200)
    unit_price_eur: float = Field(gt=0, le=50_000)
    catalog_image_url: AnyHttpUrl
    rating_average: float | None = Field(default=None, ge=1.0, le=5.0)
    rating_count: int = Field(default=0, ge=0)


class OrderEvent(_StrictBaseModel):
    """Structured order event with anonymized customer identifier."""

    order_id: str = Field(min_length=4, max_length=64)
    user_id_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    parent_asin: str = Field(min_length=5, max_length=32)
    supplier_id: str = Field(min_length=3, max_length=64)
    order_timestamp: AwareDatetime
    quantity: int = Field(default=1, ge=1, le=100)
    unit_price_eur: float = Field(gt=0, le=50_000)
    order_total_eur: float = Field(gt=0)
    currency: CurrencyCode = "EUR"
    country_code: str = Field(default="DE", pattern=r"^[A-Z]{2}$")

    @field_validator("order_timestamp")
    @classmethod
    def check_order_timestamp(cls, value: datetime) -> datetime:
        return _validate_timestamp_bounds(value)

    @model_validator(mode="after")
    def check_order_total(self) -> OrderEvent:
        expected = round(self.unit_price_eur * self.quantity, 2)
        if abs(self.order_total_eur - expected) > 0.02:
            raise ValueError(
                f"order_total_eur ({self.order_total_eur}) mismatches "
                f"unit_price_eur * quantity ({expected})"
            )
        return self


class ReturnClaimEvent(_StrictBaseModel):
    """Multimodal return claim linking structured order info, text, and images."""

    return_id: str = Field(min_length=4, max_length=64)
    order_id: str = Field(min_length=4, max_length=64)
    user_id_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    parent_asin: str = Field(min_length=5, max_length=32)
    supplier_id: str = Field(min_length=3, max_length=64)
    order_timestamp: AwareDatetime
    return_timestamp: AwareDatetime
    unit_price_eur: float = Field(gt=0, le=50_000)
    refund_amount_eur: float = Field(gt=0, le=50_000)
    return_reason: ReturnReason
    claim_text: str = Field(min_length=1, max_length=4000)
    review_rating: int = Field(ge=1, le=5)
    catalog_image_url: AnyHttpUrl
    customer_image_url: AnyHttpUrl
    is_synthetic_fraud: bool = False
    fraud_scenario: FraudScenario = "none"

    @field_validator("order_timestamp", "return_timestamp")
    @classmethod
    def check_timestamps(cls, value: datetime) -> datetime:
        return _validate_timestamp_bounds(value)

    @model_validator(mode="after")
    def check_return_consistency(self) -> ReturnClaimEvent:
        if self.return_timestamp < self.order_timestamp:
            raise ValueError("return_timestamp cannot precede order_timestamp")
        if (self.return_timestamp - self.order_timestamp) > timedelta(days=365):
            raise ValueError("return_timestamp cannot exceed 365 days after order_timestamp")
        if self.refund_amount_eur > round(self.unit_price_eur, 2) + 0.01:
            raise ValueError("refund_amount_eur cannot exceed unit_price_eur")

        fraud_types = {"wrong_item_swap", "text_image_contradiction", "serial_returner"}
        non_fraud_types = {"none", "hard_negative"}
        if self.is_synthetic_fraud and self.fraud_scenario not in fraud_types:
            raise ValueError(
                f"is_synthetic_fraud=True requires fraud_scenario in {sorted(fraud_types)}"
            )
        if not self.is_synthetic_fraud and self.fraud_scenario not in non_fraud_types:
            raise ValueError(
                f"is_synthetic_fraud=False requires fraud_scenario in {sorted(non_fraud_types)}"
            )
        return self


class DLQRejectedEvent(_StrictBaseModel):
    """Dead Letter Queue record capturing contract-rejected payloads safely."""

    dlq_id: str = Field(default_factory=lambda: str(uuid4()))
    source_table: str = Field(min_length=1, max_length=64)
    rejected_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    error_count: int = Field(ge=1)
    error_summary: str = Field(min_length=1, max_length=1000)
    error_details_json: str
    raw_payload_json: str

    @classmethod
    def from_validation_error(
        cls,
        source_table: str,
        raw_record: Mapping[str, Any],
        exc: ValidationError,
    ) -> DLQRejectedEvent:
        """Build a sanitized DLQ event from a Pydantic ValidationError."""
        errors = [
            {"loc": list(err["loc"]), "msg": err["msg"], "type": err["type"]}
            for err in exc.errors()
        ]
        summary_parts = [
            f"{'.'.join(str(part) for part in err['loc']) or '__root__'}: {err['msg']}"
            for err in errors
        ]
        summary = "; ".join(summary_parts)[:1000] or "Validation failed"
        sanitized_payload = _sanitize_payload(raw_record)

        return cls(
            source_table=source_table,
            error_count=len(errors),
            error_summary=summary,
            error_details_json=json.dumps(errors, ensure_ascii=False),
            raw_payload_json=json.dumps(sanitized_payload, default=str, ensure_ascii=False),
        )


def validate_records[T: BaseModel](
    records: Iterable[Mapping[str, Any]],
    model_cls: type[T],
    source_table: str,
) -> tuple[list[T], list[DLQRejectedEvent]]:
    """Validate records against a Pydantic contract and route failures to DLQ."""
    valid: list[T] = []
    rejected: list[DLQRejectedEvent] = []

    for record in records:
        try:
            valid.append(model_cls.model_validate(record))
        except ValidationError as exc:
            rejected.append(
                DLQRejectedEvent.from_validation_error(
                    source_table=source_table,
                    raw_record=record,
                    exc=exc,
                )
            )
    return valid, rejected
