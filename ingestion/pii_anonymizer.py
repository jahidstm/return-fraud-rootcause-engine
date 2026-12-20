"""DSGVO/GDPR salted SHA-256 PII anonymization before warehouse ingestion."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable, Mapping
from typing import Any

from dotenv import load_dotenv

DEFAULT_SALT_ENV_VAR = "PII_HASH_SALT"
MIN_SALT_LENGTH = 16
DEFAULT_PII_FIELDS = ("user_id",)
DEFAULT_DROP_FIELDS = ("email", "phone", "customer_name", "shipping_address")


def _validate_salt(salt: str, env_var: str = DEFAULT_SALT_ENV_VAR) -> str:
    """Validate that the configured hashing salt is non-empty and not a placeholder."""
    cleaned = salt.strip()
    if not cleaned:
        raise ValueError(f"Missing required PII salt in environment variable '{env_var}'.")
    if len(cleaned) < MIN_SALT_LENGTH:
        raise ValueError(
            f"PII salt in '{env_var}' must be at least {MIN_SALT_LENGTH} characters long."
        )
    if cleaned.lower().startswith("replace-with"):
        raise ValueError(
            f"PII salt in '{env_var}' cannot use a template placeholder value."
        )
    return cleaned


def load_pii_salt(env_var: str = DEFAULT_SALT_ENV_VAR, *, load_env: bool = True) -> str:
    """Load and validate the PII hashing salt from environment variables."""
    if load_env:
        load_dotenv(override=False)
    return _validate_salt(os.getenv(env_var, ""), env_var=env_var)


def hash_pii_value(
    raw_value: str,
    salt: str | None = None,
    *,
    normalize_case: bool = True,
) -> str:
    """Compute a deterministic salted SHA-256 hex digest for a raw PII identifier."""
    if not isinstance(raw_value, str):
        raise ValueError("raw_value must be a non-empty string.")
    cleaned = raw_value.strip()
    if not cleaned:
        raise ValueError("raw_value cannot be empty or whitespace.")

    resolved_salt = (
        _validate_salt(salt, env_var="salt") if salt is not None else load_pii_salt()
    )
    normalized = cleaned.lower() if normalize_case else cleaned
    digest = hashlib.sha256(f"{resolved_salt}:{normalized}".encode()).hexdigest()
    return digest


def anonymize_record(
    record: Mapping[str, Any],
    *,
    salt: str | None = None,
    pii_fields: tuple[str, ...] = DEFAULT_PII_FIELDS,
    drop_fields: tuple[str, ...] = DEFAULT_DROP_FIELDS,
) -> dict[str, Any]:
    """Replace raw PII fields with salted hashes and drop direct contact attributes."""
    resolved_salt = (
        _validate_salt(salt, env_var="salt") if salt is not None else load_pii_salt()
    )
    anonymized = dict(record)

    for field in pii_fields:
        if field not in anonymized:
            continue
        raw_val = anonymized.pop(field)
        if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
            anonymized[f"{field}_hash"] = None
        else:
            anonymized[f"{field}_hash"] = hash_pii_value(
                str(raw_val), salt=resolved_salt
            )

    for drop_field in drop_fields:
        anonymized.pop(drop_field, None)

    return anonymized


def anonymize_batch(
    records: Iterable[Mapping[str, Any]],
    *,
    salt: str | None = None,
    pii_fields: tuple[str, ...] = DEFAULT_PII_FIELDS,
    drop_fields: tuple[str, ...] = DEFAULT_DROP_FIELDS,
) -> list[dict[str, Any]]:
    """Anonymize a stream of records using a single resolved salt."""
    resolved_salt = (
        _validate_salt(salt, env_var="salt") if salt is not None else load_pii_salt()
    )
    return [
        anonymize_record(
            record,
            salt=resolved_salt,
            pii_fields=pii_fields,
            drop_fields=drop_fields,
        )
        for record in records
    ]
