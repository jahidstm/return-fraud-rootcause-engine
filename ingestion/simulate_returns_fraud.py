"""Synthetic order, return-claim, and controlled fraud simulator with DLQ routing."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from contracts.return_event_schema import (
    DLQRejectedEvent,
    OrderEvent,
    ReturnClaimEvent,
    ReturnReason,
    validate_records,
)
from ingestion.pii_anonymizer import anonymize_record, hash_pii_value, load_pii_salt

DEFAULT_INPUT_REVIEWS = Path("data/interim/amazon_reviews_subset.parquet")
DEFAULT_OUTPUT_DIR = Path("data/processed")
DACH_COUNTRIES = ("DE", "DE", "DE", "AT", "CH")

CONTRADICTION_CLAIMS = (
    "Arrived completely shattered with torn seams and a broken zipper, totally unusable.",
    "Screen is heavily cracked across the front and casing is crushed on arrival.",
    "Severe structural defect: ripped fabric, missing buttons, and water stains.",
    "Item came snapped in half with deep scratches all over the surface.",
)
WRONG_ITEM_CLAIMS = (
    "Opened the parcel and found a completely different item inside.",
    "Wrong product shipped; the item in the box does not match what I ordered.",
    "Received an unrelated low-cost item instead of the product shown in the catalog.",
)
HARD_NEGATIVE_CLAIMS = (
    "Stitching looks slightly loose under dim lighting; requesting return due to minor defect.",
    "Faint scuff on the corner visible only at an angle, not satisfied with finish.",
    "Color appears darker in person than on the product page and packaging was slightly dented.",
)
SERIAL_RETURNER_IDS = tuple(f"serial_returner_acct_{idx:03d}" for idx in range(1, 9))


@dataclass(frozen=True)
class SimulationResult:
    """Validated simulation outputs and DLQ-rejected records."""

    orders: list[OrderEvent]
    return_claims: list[ReturnClaimEvent]
    dlq_events: list[DLQRejectedEvent]
    summary: dict[str, Any]


def _parse_iso_timestamp(value: Any, fallback: datetime) -> datetime:
    """Parse an ISO-8601 string or datetime into a bounded UTC datetime."""
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=UTC)
    elif isinstance(value, str) and value.strip():
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            dt = dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            dt = fallback
    else:
        dt = fallback

    now = datetime.now(UTC)
    min_dt = datetime(2015, 1, 15, tzinfo=UTC)
    if dt < min_dt:
        return min_dt
    if dt > now - timedelta(hours=2):
        return now - timedelta(hours=2)
    return dt


def _infer_return_reason(claim_text: str, rating: int, rng: random.Random) -> ReturnReason:
    """Map review claim text and rating to a structured return reason code."""
    text = claim_text.lower()
    if any(word in text for word in ("broken", "cracked", "damaged", "torn", "ripped", "shatter")):
        return "damaged"
    if any(word in text for word in ("wrong", "different item", "not what i ordered")):
        return "wrong_item"
    if any(word in text for word in ("size", "small", "large", "tight", "loose", "fit")):
        return "size_fit"
    if any(word in text for word in ("defect", "cheap", "fell apart", "stopped working", "poor")):
        return "quality_defect"
    if rating <= 2:
        return rng.choice(("not_as_described", "quality_defect", "damaged"))
    return rng.choice(("size_fit", "not_as_described", "changed_mind"))


def _pick_different_image(
    current_asin: str,
    image_pool: list[tuple[str, str]],
    rng: random.Random,
) -> str:
    """Select an image URL belonging to a different parent_asin for wrong-item swaps."""
    alternatives = [url for asin, url in image_pool if asin != current_asin]
    if alternatives:
        return rng.choice(alternatives)
    return "https://m.media-amazon.com/images/I/placeholder-swap.jpg"


def _build_malformed_record(
    base_record: dict[str, Any],
    defect_kind: int,
) -> dict[str, Any]:
    """Inject a realistic upstream schema violation to exercise DLQ routing."""
    corrupted = dict(base_record)
    kind = defect_kind % 5
    if kind == 0:
        corrupted["unit_price_eur"] = -19.99
        corrupted["email"] = "leaked.customer@example.de"
    elif kind == 1:
        corrupted["customer_image_url"] = "not-a-valid-http-url"
    elif kind == 2:
        order_dt = datetime.fromisoformat(str(corrupted["order_timestamp"]))
        corrupted["return_timestamp"] = (order_dt - timedelta(days=5)).isoformat()
    elif kind == 3:
        corrupted["review_rating"] = 7
    else:
        corrupted["user_id_hash"] = "raw_unhashed_user_id"
        corrupted["user_id"] = "raw_unhashed_user_id"
    return corrupted


def simulate_orders_and_returns(
    reviews: Sequence[Mapping[str, Any]],
    *,
    salt: str | None = None,
    seed: int = 42,
    fraud_rate: float = 0.07,
    hard_negative_rate: float = 0.05,
    malformed_rate: float = 0.01,
    non_returned_order_ratio: float = 1.2,
) -> SimulationResult:
    """Generate DSGVO-anonymized orders, return claims (6-8% fraud), and DLQ events."""
    if not 0.06 <= fraud_rate <= 0.08:
        raise ValueError("fraud_rate must be between 0.06 and 0.08 per evaluation design.")
    if not 0.0 <= hard_negative_rate <= 0.25:
        raise ValueError("hard_negative_rate must be between 0.0 and 0.25.")
    if not 0.0 <= malformed_rate <= 0.20:
        raise ValueError("malformed_rate must be between 0.0 and 0.20.")

    resolved_salt = salt if salt is not None else load_pii_salt()
    rng = random.Random(seed)
    total_reviews = len(reviews)
    if total_reviews == 0:
        return SimulationResult(
            orders=[],
            return_claims=[],
            dlq_events=[],
            summary={"input_reviews": 0, "valid_orders": 0, "valid_returns": 0, "dlq_count": 0},
        )

    image_pool = [
        (str(row["parent_asin"]), str(row["catalog_image_url"]))
        for row in reviews
        if row.get("parent_asin") and row.get("catalog_image_url")
    ]
    prices = sorted(float(row.get("unit_price_eur", 25.0)) for row in reviews)
    high_value_cutoff = prices[int(0.75 * (len(prices) - 1))]

    # Allocate exact scenario indices so overall fraud rate stays strictly within target bounds.
    n_fraud = max(1, round(total_reviews * fraud_rate)) if total_reviews >= 15 else 0
    n_hard_neg = round(total_reviews * hard_negative_rate)
    n_malformed = max(1, round(total_reviews * malformed_rate)) if malformed_rate > 0 else 0

    all_indices = list(range(total_reviews))
    rng.shuffle(all_indices)

    high_value_indices = [
        idx
        for idx in all_indices
        if float(reviews[idx].get("unit_price_eur", 0)) >= high_value_cutoff
    ]
    n_serial = round(n_fraud * 0.25)
    serial_indices = set(high_value_indices[:n_serial])
    remaining = [idx for idx in all_indices if idx not in serial_indices]

    n_remaining_fraud = max(0, n_fraud - len(serial_indices))
    n_wrong_item = round(n_remaining_fraud * 0.53)
    n_contradiction = n_remaining_fraud - n_wrong_item

    wrong_item_indices = set(remaining[:n_wrong_item])
    contradiction_indices = set(remaining[n_wrong_item : n_wrong_item + n_contradiction])
    hard_neg_indices = set(
        remaining[n_wrong_item + n_contradiction : n_wrong_item + n_contradiction + n_hard_neg]
    )

    serial_hashes = [hash_pii_value(uid, salt=resolved_salt) for uid in SERIAL_RETURNER_IDS]
    fallback_ts = datetime(2024, 6, 1, tzinfo=UTC)

    raw_orders: list[dict[str, Any]] = []
    raw_returns: list[dict[str, Any]] = []

    for idx, row in enumerate(reviews):
        anon = anonymize_record(row, salt=resolved_salt)
        order_id = f"ord_{idx + 1:06d}"
        return_id = f"ret_{idx + 1:06d}"
        unit_price = round(float(anon.get("unit_price_eur", 29.99)), 2)

        return_dt = _parse_iso_timestamp(anon.get("review_timestamp"), fallback=fallback_ts)
        delivery_gap_days = rng.randint(2, 28)
        order_dt = max(
            datetime(2015, 1, 1, tzinfo=UTC),
            return_dt - timedelta(days=delivery_gap_days),
        )
        if return_dt < order_dt:
            return_dt = order_dt + timedelta(days=2)

        user_id_hash = anon.get("user_id_hash")
        parent_asin = str(anon.get("parent_asin", ""))
        supplier_id = str(anon.get("supplier_id", ""))
        catalog_image_url = str(anon.get("catalog_image_url", ""))
        customer_image_url = str(anon.get("customer_image_url", ""))
        claim_text = str(anon.get("claim_text", "Product returned."))
        review_rating = int(anon.get("review_rating", 2))
        return_reason = _infer_return_reason(claim_text, review_rating, rng)
        is_fraud = False
        fraud_scenario = "none"

        if idx in wrong_item_indices:
            is_fraud = True
            fraud_scenario = "wrong_item_swap"
            customer_image_url = _pick_different_image(parent_asin, image_pool, rng)
            return_reason = "wrong_item"
            claim_text = rng.choice(WRONG_ITEM_CLAIMS)
        elif idx in contradiction_indices:
            is_fraud = True
            fraud_scenario = "text_image_contradiction"
            customer_image_url = catalog_image_url
            return_reason = "damaged"
            claim_text = rng.choice(CONTRADICTION_CLAIMS)
        elif idx in serial_indices:
            is_fraud = True
            fraud_scenario = "serial_returner"
            user_id_hash = rng.choice(serial_hashes)
            return_reason = rng.choice(("damaged", "not_as_described", "wrong_item"))
        elif idx in hard_neg_indices:
            is_fraud = False
            fraud_scenario = "hard_negative"
            return_reason = rng.choice(("damaged", "quality_defect"))
            claim_text = f"{claim_text[:300]} {rng.choice(HARD_NEGATIVE_CLAIMS)}".strip()

        raw_orders.append(
            {
                "order_id": order_id,
                "user_id_hash": user_id_hash,
                "parent_asin": parent_asin,
                "supplier_id": supplier_id,
                "order_timestamp": order_dt.isoformat(),
                "quantity": 1,
                "unit_price_eur": unit_price,
                "order_total_eur": unit_price,
                "currency": "EUR",
                "country_code": rng.choice(DACH_COUNTRIES),
            }
        )

        refund_factor = 1.0 if is_fraud else rng.choice((1.0, 1.0, 1.0, 0.85))
        refund_amount = max(0.01, round(unit_price * refund_factor, 2))
        raw_returns.append(
            {
                "return_id": return_id,
                "order_id": order_id,
                "user_id_hash": user_id_hash,
                "parent_asin": parent_asin,
                "supplier_id": supplier_id,
                "order_timestamp": order_dt.isoformat(),
                "return_timestamp": return_dt.isoformat(),
                "unit_price_eur": unit_price,
                "refund_amount_eur": refund_amount,
                "return_reason": return_reason,
                "claim_text": claim_text,
                "review_rating": review_rating,
                "catalog_image_url": catalog_image_url,
                "customer_image_url": customer_image_url,
                "is_synthetic_fraud": is_fraud,
                "fraud_scenario": fraud_scenario,
            }
        )

    # Generate non-returned orders so downstream return rates reflect realistic 40-50% e-commerce.
    n_extra_orders = round(total_reviews * non_returned_order_ratio)
    for extra_idx in range(n_extra_orders):
        template = raw_orders[extra_idx % len(raw_orders)]
        base_dt = datetime.fromisoformat(str(template["order_timestamp"]))
        shifted_dt = max(
            datetime(2015, 1, 1, tzinfo=UTC),
            base_dt - timedelta(days=rng.randint(1, 90)),
        )
        qty = rng.choice((1, 1, 1, 2))
        unit_price = float(template["unit_price_eur"])
        raw_orders.append(
            {
                "order_id": f"ord_nr_{extra_idx + 1:06d}",
                "user_id_hash": hash_pii_value(
                    f"non_return_buyer_{extra_idx:06d}", salt=resolved_salt
                ),
                "parent_asin": template["parent_asin"],
                "supplier_id": template["supplier_id"],
                "order_timestamp": shifted_dt.isoformat(),
                "quantity": qty,
                "unit_price_eur": unit_price,
                "order_total_eur": round(unit_price * qty, 2),
                "currency": "EUR",
                "country_code": rng.choice(DACH_COUNTRIES),
            }
        )

    # Append controlled malformed return events so DLQ routing is continuously exercised.
    for defect_idx in range(n_malformed):
        base = raw_returns[defect_idx % len(raw_returns)]
        malformed = _build_malformed_record(
            {**base, "return_id": f"ret_bad_{defect_idx + 1:04d}"},
            defect_kind=defect_idx,
        )
        raw_returns.append(malformed)

    valid_orders, dlq_orders = validate_records(raw_orders, OrderEvent, "orders")
    valid_returns, dlq_returns = validate_records(raw_returns, ReturnClaimEvent, "return_claims")
    all_dlq = [*dlq_orders, *dlq_returns]

    fraud_count = sum(1 for item in valid_returns if item.is_synthetic_fraud)
    actual_fraud_rate = round(fraud_count / len(valid_returns), 4) if valid_returns else 0.0
    scenario_counts: dict[str, int] = {}
    for item in valid_returns:
        scenario_counts[item.fraud_scenario] = scenario_counts.get(item.fraud_scenario, 0) + 1

    summary = {
        "input_reviews": total_reviews,
        "valid_orders": len(valid_orders),
        "valid_returns": len(valid_returns),
        "dlq_rejected": len(all_dlq),
        "fraud_count": fraud_count,
        "actual_fraud_rate": actual_fraud_rate,
        "scenario_counts": scenario_counts,
    }
    return SimulationResult(
        orders=valid_orders,
        return_claims=valid_returns,
        dlq_events=all_dlq,
        summary=summary,
    )


def run_simulation(
    *,
    input_reviews_path: Path = DEFAULT_INPUT_REVIEWS,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = 42,
    fraud_rate: float = 0.07,
    hard_negative_rate: float = 0.05,
    malformed_rate: float = 0.01,
) -> dict[str, Any]:
    """Read extracted reviews Parquet, run simulation, and save validated + DLQ Parquets."""
    reviews_df = pd.read_parquet(input_reviews_path)
    result = simulate_orders_and_returns(
        reviews_df.to_dict(orient="records"),
        seed=seed,
        fraud_rate=fraud_rate,
        hard_negative_rate=hard_negative_rate,
        malformed_rate=malformed_rate,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    orders_path = output_dir / "orders.parquet"
    returns_path = output_dir / "return_claims.parquet"
    dlq_path = output_dir / "dlq_rejected_events.parquet"

    pd.DataFrame([row.model_dump(mode="json") for row in result.orders]).to_parquet(
        orders_path, index=False
    )
    pd.DataFrame([row.model_dump(mode="json") for row in result.return_claims]).to_parquet(
        returns_path, index=False
    )
    pd.DataFrame([row.model_dump(mode="json") for row in result.dlq_events]).to_parquet(
        dlq_path, index=False
    )

    return {
        **result.summary,
        "orders_path": str(orders_path),
        "returns_path": str(returns_path),
        "dlq_path": str(dlq_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate orders, return claims (6-8% fraud + hard negatives), and DLQ events."
    )
    parser.add_argument("--input-reviews", type=Path, default=DEFAULT_INPUT_REVIEWS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fraud-rate", type=float, default=0.07)
    parser.add_argument("--hard-negative-rate", type=float, default=0.05)
    parser.add_argument("--malformed-rate", type=float, default=0.01)
    args = parser.parse_args()

    summary = run_simulation(
        input_reviews_path=args.input_reviews,
        output_dir=args.output_dir,
        seed=args.seed,
        fraud_rate=args.fraud_rate,
        hard_negative_rate=args.hard_negative_rate,
        malformed_rate=args.malformed_rate,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
