"""Persistence helpers for scraped datasets."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import polars as pl
import sqlite3

from ..config import Settings
from ..models import ProductListingList


@dataclass
class PersistedArtifacts:
    """Paths and dataframe output from a scrape run."""

    dataframe: pd.DataFrame
    parquet_path: Optional[Path]
    sqlite_path: Optional[Path]
    csv_path: Optional[Path]


def listings_to_polars(listings: ProductListingList) -> pl.DataFrame:
    if not listings:
        raise ValueError("No listings provided for conversion.")
    return pl.DataFrame([listing.dict() for listing in listings])


def persist_artifacts(df: pd.DataFrame, settings: Settings) -> PersistedArtifacts:
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    parquet_path = settings.data_dir / f"raw_listings_{timestamp}.parquet"
    sqlite_path = settings.data_dir / "listings.sqlite"
    csv_path = settings.data_dir / f"raw_listings_{timestamp}.csv"

    settings.data_dir.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    if "collected_at" in df.columns:
        df["collected_at"] = pd.to_datetime(df["collected_at"], errors="coerce").dt.tz_localize(None).astype(str)

    # Ensure all object columns are str type for Parquet serialization
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str).replace('None', '')

    if df.empty:
        pl_df = pl.DataFrame({column: [] for column in df.columns})
    else:
        pl_df = pl.DataFrame(df.to_dict(orient="records"))
    pl_df.write_parquet(parquet_path)

    df.to_csv(csv_path, index=False)

    with sqlite3.connect(sqlite_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS listings (
                product_id TEXT,
                name TEXT,
                store TEXT,
                price REAL,
                currency TEXT,
                url TEXT,
                category TEXT,
                seller TEXT,
                collected_at TEXT,
                raw_price TEXT,
                search_term TEXT
            )
            """
        )
        rows = [tuple(row) for row in df.itertuples(index=False, name=None)]
        conn.executemany(
            """
            INSERT INTO listings (
                product_id, name, store, price, currency, url,
                category, seller, collected_at, raw_price, search_term
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()

    return PersistedArtifacts(
        dataframe=df,
        parquet_path=parquet_path,
        sqlite_path=sqlite_path,
        csv_path=csv_path,
    )
