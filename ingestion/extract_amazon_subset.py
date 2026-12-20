"""Streaming extractor for McAuley-Lab/Amazon-Reviews-2023 on Hugging Face Hub."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

HF_DATASET_BASE_URL = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
)
SUPPORTED_CATEGORIES = ("Amazon_Fashion", "Electronics")
USD_TO_EUR_RATE = 0.92
DEFAULT_OUTPUT_DIR = Path("data/interim")
IMAGE_KEYS = ("hi_res", "large_image_url", "large", "medium_image_url", "small_image_url", "thumb")
PRICE_PATTERN = re.compile(r"(\d+(?:\.\d{1,2})?)")


def build_hf_urls(category: str) -> tuple[str, str]:
    """Return raw review and metadata JSONL URLs for a supported category."""
    if category not in SUPPORTED_CATEGORIES:
        raise ValueError(
            f"Unsupported category '{category}'. Expected one of {SUPPORTED_CATEGORIES}."
        )
    review_url = f"{HF_DATASET_BASE_URL}/review_categories/{category}.jsonl"
    meta_url = f"{HF_DATASET_BASE_URL}/meta_categories/meta_{category}.jsonl"
    return review_url, meta_url


def extract_image_url(images: Any) -> str | None:
    """Return the highest-resolution HTTP(S) image URL from a review or catalog image list."""
    if not isinstance(images, list):
        return None
    for item in images:
        if isinstance(item, str) and item.startswith(("http://", "https://")):
            return item.strip()
        if isinstance(item, dict):
            for key in IMAGE_KEYS:
                candidate = item.get(key)
                if isinstance(candidate, str) and candidate.startswith(("http://", "https://")):
                    return candidate.strip()
    return None


def parse_price_eur(raw_price: Any, parent_asin: str, category: str) -> tuple[float, bool]:
    """Parse USD price into EUR or impute a deterministic category-realistic EUR price."""
    usd_value: float | None = None
    if isinstance(raw_price, int | float) and raw_price > 0:
        usd_value = float(raw_price)
    elif isinstance(raw_price, str):
        match = PRICE_PATTERN.search(raw_price.replace(",", ""))
        if match:
            parsed = float(match.group(1))
            if parsed > 0:
                usd_value = parsed

    if usd_value is not None:
        return round(usd_value * USD_TO_EUR_RATE, 2), False

    low, high = (25.0, 350.0) if category == "Electronics" else (15.0, 120.0)
    digest_int = int(hashlib.sha256(parent_asin.encode()).hexdigest()[:8], 16)
    ratio = (digest_int % 10_000) / 10_000.0
    imputed = round(low + ratio * (high - low), 2)
    return imputed, True


def derive_supplier_id(store_name: str) -> str:
    """Generate a deterministic supplier identifier from a catalog store name."""
    cleaned = store_name.strip().lower() or "independent_seller"
    return f"sup_{hashlib.sha256(cleaned.encode()).hexdigest()[:10]}"


def parse_epoch_ms(timestamp_ms: Any) -> str | None:
    """Convert epoch milliseconds to a UTC ISO-8601 timestamp string."""
    if not isinstance(timestamp_ms, int | float) or timestamp_ms <= 0:
        return None
    try:
        dt = datetime.fromtimestamp(float(timestamp_ms) / 1000.0, tz=UTC)
    except (OverflowError, OSError, ValueError):
        return None
    return dt.isoformat()


def stream_jsonl(
    url: str,
    *,
    hf_token: str | None = None,
    timeout: int = 30,
) -> Iterator[dict[str, Any]]:
    """Stream JSON objects line by line from a Hugging Face Hub JSONL file."""
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
    with requests.get(url, headers=headers, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            try:
                parsed = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                yield parsed


def extract_review_candidates(
    review_stream: Iterable[dict[str, Any]],
    *,
    max_rating: float = 3.0,
    target_samples: int = 6000,
    max_scan_rows: int = 400_000,
) -> list[dict[str, Any]]:
    """Sample image-bearing low-rating reviews from a raw review stream."""
    candidates: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, int]] = set()

    for scanned, row in enumerate(review_stream, start=1):
        if scanned > max_scan_rows:
            break

        rating = row.get("rating")
        if not isinstance(rating, int | float) or rating < 1 or rating > max_rating:
            continue

        customer_image_url = extract_image_url(row.get("images"))
        if not customer_image_url:
            continue

        parent_asin = str(row.get("parent_asin") or "").strip()
        user_id = str(row.get("user_id") or "").strip()
        text = str(row.get("text") or "").strip()
        title = str(row.get("title") or "").strip()
        timestamp_ms = row.get("timestamp")
        review_timestamp = parse_epoch_ms(timestamp_ms)

        if not (parent_asin and user_id and text and review_timestamp):
            continue

        dedup_key = (user_id, parent_asin, int(timestamp_ms))
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        claim_text = f"{title}. {text}".strip(". ") if title else text
        candidates.append(
            {
                "parent_asin": parent_asin,
                "user_id": user_id,
                "review_rating": int(round(float(rating))),
                "review_timestamp": review_timestamp,
                "claim_text": claim_text[:4000],
                "customer_image_url": customer_image_url,
                "verified_purchase": bool(row.get("verified_purchase", False)),
            }
        )
        if len(candidates) >= target_samples:
            break

    return candidates


def extract_matching_metadata(
    meta_stream: Iterable[dict[str, Any]],
    target_asins: set[str],
    *,
    category: str,
    max_scan_rows: int = 1_000_000,
) -> dict[str, dict[str, Any]]:
    """Stream catalog metadata and keep records matching the sampled parent_asins."""
    matched: dict[str, dict[str, Any]] = {}
    if not target_asins:
        return matched

    for scanned, row in enumerate(meta_stream, start=1):
        if scanned > max_scan_rows or len(matched) >= len(target_asins):
            break

        parent_asin = str(row.get("parent_asin") or "").strip()
        if parent_asin not in target_asins or parent_asin in matched:
            continue

        catalog_image_url = extract_image_url(row.get("images"))
        if not catalog_image_url:
            continue

        product_title = str(row.get("title") or f"{category} Item {parent_asin}").strip()[:500]
        supplier_name = str(row.get("store") or "Independent Seller").strip()[:200]
        supplier_name = supplier_name or "Independent Seller"
        unit_price_eur, price_is_imputed = parse_price_eur(
            row.get("price"), parent_asin=parent_asin, category=category
        )

        raw_avg = row.get("average_rating")
        rating_average = (
            round(float(raw_avg), 2)
            if isinstance(raw_avg, int | float) and 1.0 <= float(raw_avg) <= 5.0
            else None
        )
        raw_count = row.get("rating_number")
        rating_count = (
            int(raw_count) if isinstance(raw_count, int | float) and raw_count >= 0 else 0
        )

        matched[parent_asin] = {
            "parent_asin": parent_asin,
            "product_title": product_title,
            "category": category,
            "supplier_id": derive_supplier_id(supplier_name),
            "supplier_name": supplier_name,
            "unit_price_eur": unit_price_eur,
            "catalog_image_url": catalog_image_url,
            "rating_average": rating_average,
            "rating_count": rating_count,
            "price_is_imputed": price_is_imputed,
        }

    return matched


def join_reviews_with_catalog(
    reviews: list[dict[str, Any]],
    catalog_by_asin: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Inner-join sampled reviews with catalog metadata on parent_asin."""
    joined_reviews: list[dict[str, Any]] = []
    used_asins: set[str] = set()

    for review in reviews:
        catalog = catalog_by_asin.get(review["parent_asin"])
        if catalog is None:
            continue
        used_asins.add(review["parent_asin"])
        joined_reviews.append(
            {
                **review,
                "product_title": catalog["product_title"],
                "category": catalog["category"],
                "supplier_id": catalog["supplier_id"],
                "supplier_name": catalog["supplier_name"],
                "unit_price_eur": catalog["unit_price_eur"],
                "catalog_image_url": catalog["catalog_image_url"],
                "price_is_imputed": catalog["price_is_imputed"],
            }
        )

    catalog_records = [
        {k: v for k, v in catalog_by_asin[asin].items() if k != "price_is_imputed"}
        for asin in sorted(used_asins)
    ]
    return joined_reviews, catalog_records


def run_extraction(
    *,
    category: str = "Amazon_Fashion",
    target_samples: int = 6000,
    max_rating: float = 3.0,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    max_review_scan: int = 400_000,
    max_meta_scan: int = 1_000_000,
) -> dict[str, Any]:
    """Stream reviews and catalog metadata from Hugging Face and save Parquet subsets."""
    load_dotenv(override=False)
    hf_token = os.getenv("HF_TOKEN", "").strip() or None
    if hf_token and hf_token.startswith("hf_replace"):
        hf_token = None

    review_url, meta_url = build_hf_urls(category)
    reviews = extract_review_candidates(
        stream_jsonl(review_url, hf_token=hf_token),
        max_rating=max_rating,
        target_samples=target_samples,
        max_scan_rows=max_review_scan,
    )
    target_asins = {row["parent_asin"] for row in reviews}
    catalog_by_asin = extract_matching_metadata(
        stream_jsonl(meta_url, hf_token=hf_token),
        target_asins,
        category=category,
        max_scan_rows=max_meta_scan,
    )
    joined_reviews, catalog_records = join_reviews_with_catalog(reviews, catalog_by_asin)

    output_dir.mkdir(parents=True, exist_ok=True)
    reviews_path = output_dir / "amazon_reviews_subset.parquet"
    catalog_path = output_dir / "amazon_catalog_subset.parquet"

    pd.DataFrame(joined_reviews).to_parquet(reviews_path, index=False)
    pd.DataFrame(catalog_records).to_parquet(catalog_path, index=False)

    return {
        "category": category,
        "reviews_sampled": len(reviews),
        "unique_asins_requested": len(target_asins),
        "catalog_matched": len(catalog_records),
        "joined_records": len(joined_reviews),
        "reviews_path": str(reviews_path),
        "catalog_path": str(catalog_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream image-bearing Amazon Reviews 2023 records joined with catalog metadata."
    )
    parser.add_argument("--category", default="Amazon_Fashion", choices=SUPPORTED_CATEGORIES)
    parser.add_argument("--target-samples", type=int, default=6000)
    parser.add_argument("--max-rating", type=float, default=3.0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-review-scan", type=int, default=400_000)
    parser.add_argument("--max-meta-scan", type=int, default=1_000_000)
    args = parser.parse_args()

    summary = run_extraction(
        category=args.category,
        target_samples=args.target_samples,
        max_rating=args.max_rating,
        output_dir=args.output_dir,
        max_review_scan=args.max_review_scan,
        max_meta_scan=args.max_meta_scan,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
