"""Pydantic v2 data contracts and Dead Letter Queue (DLQ) schemas."""

from contracts.return_event_schema import (
    CurrencyCode,
    DLQRejectedEvent,
    FraudScenario,
    OrderEvent,
    ProductCatalogRecord,
    ReturnClaimEvent,
    ReturnReason,
    validate_records,
)

__all__ = [
    "CurrencyCode",
    "DLQRejectedEvent",
    "FraudScenario",
    "OrderEvent",
    "ProductCatalogRecord",
    "ReturnClaimEvent",
    "ReturnReason",
    "validate_records",
]
