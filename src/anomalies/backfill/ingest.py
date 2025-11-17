"""Utilities for ingesting historical datasets into the canonical storage layout."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from ..config import Settings, load_settings
from ..models import ProductListing
from ..storage.persistence import PersistedArtifacts, persist_artifacts

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestOptions:
    input_path: Path
    file_format: Optional[str] = None
    default_store: Optional[str] = None
    default_currency: Optional[str] = None
    default_search_term: Optional[str] = None
    default_collected_at: Optional[str] = None
    data_dir_override: Optional[Path] = None


_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "product_id": ("product_id", "asin", "id", "item_id"),
    "name": ("name", "title", "product_name"),
    "store": ("store", "marketplace", "site", "platform"),
    "price": ("price", "current_price", "amount", "price_usd"),
    "currency": ("currency", "currency_code", "currency_iso"),
    "url": ("url", "product_url", "link", "detail_page_url"),
    "category": ("category", "department"),
    "seller": ("seller", "brand", "merchant", "storefront"),
    "collected_at": ("collected_at", "timestamp", "collected_at_utc", "date"),
    "raw_price": ("raw_price", "price_text", "price_string"),
    "search_term": ("search_term", "query", "keyword"),
}

_REQUIRED_COLUMNS = {"product_id", "name", "store", "price", "currency", "url", "collected_at"}
_OPTIONAL_COLUMNS = {"category", "seller", "raw_price", "search_term"}


def _resolve_format(path: Path, explicit: Optional[str]) -> str:
    if explicit:
        return explicit.lower()
    suffix = path.suffix.lower().lstrip(".")
    if suffix in {"csv", "parquet"}:
        return suffix
    raise ValueError(
        "Unable to infer file format. Specify --format explicitly (csv or parquet)."
    )


def _load_dataframe(path: Path, file_format: str) -> pd.DataFrame:
    if file_format == "csv":
        return pd.read_csv(path)
    if file_format == "parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported format '{file_format}'.")


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalised = df.copy()
    existing = {col.lower(): col for col in normalised.columns}
    rename_map: dict[str, str] = {}

    for canonical, aliases in _COLUMN_ALIASES.items():
        for alias in aliases:
            alias_key = alias.lower()
            if alias_key in existing:
                rename_map[existing[alias_key]] = canonical
                break

    normalised = normalised.rename(columns=rename_map)
    return normalised


def _apply_defaults(df: pd.DataFrame, options: IngestOptions) -> pd.DataFrame:
    frame = df.copy()

    if "store" not in frame.columns:
        if options.default_store is None:
            raise ValueError("Store column missing and no --store default provided.")
        frame["store"] = options.default_store

    if "currency" not in frame.columns:
        if options.default_currency is None:
            raise ValueError("Currency column missing and no --currency default provided.")
        frame["currency"] = options.default_currency

    if "search_term" not in frame.columns and options.default_search_term is not None:
        frame["search_term"] = options.default_search_term

    if "collected_at" not in frame.columns:
        if options.default_collected_at is None:
            raise ValueError("Timestamp column missing and no --collected-at default provided.")
        frame["collected_at"] = options.default_collected_at

    missing = _REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    for column in _OPTIONAL_COLUMNS:
        if column not in frame.columns:
            frame[column] = None

    canonical_order = [
        "product_id",
        "name",
        "store",
        "price",
        "currency",
        "url",
        "category",
        "seller",
        "collected_at",
        "raw_price",
        "search_term",
    ]
    frame = frame[canonical_order]

    frame["product_id"] = frame["product_id"].astype(str).str.strip()
    frame["name"] = frame["name"].astype(str).str.strip()
    frame["store"] = frame["store"].astype(str).str.strip().str.lower()
    frame["currency"] = frame["currency"].astype(str).str.strip().str.upper()
    frame["url"] = frame["url"].astype(str).str.strip()

    for column in ("category", "seller", "search_term", "raw_price"):
        if column in frame.columns:
            frame[column] = frame[column].astype(str)
            frame[column] = frame[column].replace(['nan', 'None', ''], None)

    frame["collected_at"] = pd.to_datetime(frame["collected_at"], errors="coerce", utc=True)
    if frame["collected_at"].isna().any():
        raise ValueError("Unable to parse one or more collected_at timestamps.")

    frame["price"] = pd.to_numeric(frame["price"], errors="coerce")
    if frame["price"].isna().any():
        raise ValueError("Unable to parse one or more price values.")

    # Convert timestamps to ISO8601 strings for persistence
    frame["collected_at"] = frame["collected_at"].dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    return frame


def _validate_listings(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for row in df.to_dict(orient="records"):
        listing = ProductListing(**row)
        records.append(listing.model_dump(mode="python"))
    return pd.DataFrame(records)


def ingest_backfill_file(options: IngestOptions) -> PersistedArtifacts:
    file_format = _resolve_format(options.input_path, options.file_format)
    logger = LOGGER
    logger.info("Loading historical dataset from %s (format=%s)", options.input_path, file_format)

    raw_df = _load_dataframe(options.input_path, file_format)
    normalised = _normalise_columns(raw_df)
    prepared = _apply_defaults(normalised, options)
    validated = _validate_listings(prepared)

    settings = load_settings()
    if options.data_dir_override is not None:
        settings = settings.model_copy(update={"data_dir": options.data_dir_override})
        settings.data_dir.mkdir(parents=True, exist_ok=True)

    artifacts = persist_artifacts(validated, settings)
    logger.info(
        "Ingested %s listings. CSV=%s Parquet=%s",
        len(validated),
        artifacts.csv_path,
        artifacts.parquet_path,
    )
    return artifacts


__all__ = ["IngestOptions", "ingest_backfill_file"]
