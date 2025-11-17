#!/usr/bin/env python3
"""Ingest the synthetic 2025 historical datasets into the project datastore."""

from __future__ import annotations

from pathlib import Path

from anomalies.backfill.ingest import IngestOptions, ingest_backfill_file


def iter_historical_files(base_dir: Path) -> list[Path]:
    """Return all generated historical CSV files in chronological order."""
    historical_dir = base_dir / "data" / "historical"
    pattern = "historical_listings_2025*.csv"
    files = sorted(historical_dir.glob(pattern))
    if not files:
        raise SystemExit(
            f"No historical files matching '{pattern}' were found under {historical_dir}. "
            "Run scripts/generate_historical_data.py first to create them."
        )
    return files


def ingest_all(files: list[Path]) -> None:
    for index, path in enumerate(files, start=1):
        print(f"[{index}/{len(files)}] Ingesting {path.name}...")
        ingest_backfill_file(IngestOptions(input_path=path))


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    files = iter_historical_files(repo_root)
    ingest_all(files)
    print(f"Imported {len(files)} historical snapshots.")


if __name__ == "__main__":
    main()
