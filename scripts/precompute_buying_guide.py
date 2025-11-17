#!/usr/bin/env python3
"""Precompute ML buying guide recommendations for local reuse.

This script trains (or loads cached) LSTM models for each selected category,
then persists the resulting optimal buying recommendations into a JSON file
that the web application can serve without long-running training jobs.
"""

from __future__ import annotations

import argparse
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from anomalies.timeseries.buying_guide_cache import (
    BuyingGuideCache,
    window_to_payload,
)
from anomalies.timeseries.ml_buying_predictor import (
    MLBuyingTimePredictor,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "listings.sqlite"
DEFAULT_OUTPUT = DATA_DIR / "buying_guide_cache.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute optimal buying guide recommendations")
    parser.add_argument(
        "--db",
        type=Path,
        default=DB_PATH,
        help=f"Path to listings SQLite database (default: {DB_PATH})",
    )
    parser.add_argument(
        "--categories",
        nargs="*",
        help="Optional explicit list of categories to process. If omitted, all trainable categories are used.",
    )
    parser.add_argument(
        "--min-days",
        type=int,
        default=None,
        help="Override minimum historical days required (defaults to predictor setting).",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=30,
        help="Historical days fed into each training window (default: 30).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Destination JSON file (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override training epochs per category (falls back to predictor default).",
    )
    parser.add_argument(
        "--max-seconds",
        type=int,
        default=None,
        help="Cap the per-category model fit time in seconds (default: predictor setting).",
    )
    parser.add_argument(
        "--auto-scrape",
        action="store_true",
        help="Allow the predictor to trigger lightweight scrapes when data is insufficient.",
    )
    parser.add_argument(
        "--no-train",
        action="store_true",
        help="Skip training new models; only use cached models. Categories lacking a cached model will fail.",
    )
    parser.add_argument(
        "--max-categories",
        type=int,
        default=None,
        help="Limit processing to the first N eligible categories (helps keep total runtime under an hour).",
    )
    parser.add_argument(
        "--refresh-hours",
        type=int,
        default=24,
        help="Skip categories whose cached recommendation is newer than this many hours (set 0 to disable).",
    )
    return parser.parse_args()


def find_trainable_categories(db_path: Path, min_days_required: int) -> list[str]:
    query = (
        """
        SELECT search_term, COUNT(DISTINCT DATE(collected_at)) as days
        FROM listings
        WHERE search_term IS NOT NULL AND price IS NOT NULL
        GROUP BY search_term
        HAVING days >= ?
        ORDER BY days DESC, search_term
        """
    )
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(query, (min_days_required,)).fetchall()
        return [row[0] for row in rows]
    finally:
        conn.close()


def _parse_iso8601(value: str | None) -> datetime | None:
    """Best-effort parser for ISO timestamps stored in cached recommendations."""
    if not value:
        return None
    value = value.strip()
    fixup = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        return datetime.fromisoformat(fixup)
    except ValueError:
        return None


def main() -> None:
    args = parse_args()

    db_path = args.db.resolve()
    if not db_path.exists():
        raise SystemExit(f"SQLite database not found at {db_path}")

    predictor = MLBuyingTimePredictor(
        db_path,
        forecast_days=30,
        sequence_length=args.sequence_length,
        auto_scrape_on_insufficient=args.auto_scrape,
    )

    if args.epochs is not None:
        predictor.default_epochs = args.epochs

    if args.max_seconds is not None:
        predictor.max_fit_seconds = args.max_seconds

    min_days = args.min_days or (predictor.sequence_length + 10)

    if args.categories:
        categories = args.categories
    else:
        categories = find_trainable_categories(db_path, min_days)

    cache = BuyingGuideCache(args.output)
    payload_snapshot = cache.load()
    cached_categories: dict[str, dict] = {}
    if payload_snapshot:
        cached_categories = dict(payload_snapshot.get("categories", {}))

    if args.refresh_hours and args.refresh_hours > 0 and cached_categories:
        cutoff = datetime.now(UTC) - timedelta(hours=args.refresh_hours)

        def _needs_refresh(cat: str) -> bool:
            entry = cached_categories.get(cat)
            if not entry:
                return True
            updated = _parse_iso8601(entry.get("model_updated_at"))
            if updated is None:
                return True
            return updated < cutoff

        filtered = [cat for cat in categories if _needs_refresh(cat)]
        skipped = len(categories) - len(filtered)
        if skipped:
            print(
                f"Skipping {skipped} recently updated categories "
                f"(refresh_hours={args.refresh_hours})."
            )
        categories = filtered

    if args.max_categories and args.max_categories > 0:
        categories = categories[: args.max_categories]
        print(f"Limiting to first {len(categories)} categories per --max-categories.")

    if not categories:
        raise SystemExit("No categories meet the historical data requirements.")

    print(f"Processing {len(categories)} categories (min_days={min_days})")

    payload = payload_snapshot or cache.default_payload(predictor.forecast_days)
    payload["forecast_horizon_days"] = predictor.forecast_days
    categories_cache: dict[str, dict] = dict(payload.get("categories", {}))
    failure_entries: list[dict] = [dict(entry) for entry in payload.get("failures", [])]

    results: dict[str, dict] = {}
    failures: list[tuple[str, str]] = []
    durations: list[tuple[str, float]] = []

    total_categories = len(categories)
    overall_start = time.perf_counter()

    for idx, category in enumerate(categories, start=1):
        start_time = time.perf_counter()
        status_msg = ""

        # Emit a pre-run status with the best ETA we currently have
        elapsed_so_far = start_time - overall_start
        eta_remaining: float | None = None
        if durations:
            avg_prev = sum(d for _, d in durations) / len(durations)
            remaining_prev = total_categories - (idx - 1)
            eta_remaining = avg_prev * remaining_prev

        preamble = f"[{idx}/{total_categories}] {category} → starting"
        timing_suffix = f" | elapsed {elapsed_so_far:.1f}s"
        if eta_remaining is not None:
            timing_suffix += f" | est remaining ≈ {eta_remaining:.1f}s"
        print(preamble + timing_suffix, flush=True)

        try:
            window = predictor.predict_optimal_buying_window(
                category,
                auto_train=not args.no_train,
            )
            entry = window_to_payload(window, timestamp=datetime.now(UTC))
            categories_cache[category] = entry
            failure_entries = [
                failure for failure in failure_entries if failure.get("category") != category
            ]
            results[category] = entry
            status_msg = "OK" if window.model_trained else "fallback"
        except Exception as exc:  # noqa: BLE001
            reason = str(exc)
            failures.append((category, reason))
            failure_entries = [
                failure for failure in failure_entries if failure.get("category") != category
            ]
            failure_entries.append(
                {
                    "category": category,
                    "error": reason,
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            )
            status_msg = f"FAILED ({reason})"

        now = time.perf_counter()
        elapsed = now - start_time
        elapsed_total = now - overall_start
        remaining = total_categories - idx
        avg_per_category = elapsed_total / idx
        eta = avg_per_category * remaining if remaining > 0 else 0.0
        durations.append((category, elapsed))

        timing_bits = f"{elapsed:.1f}s"
        timing_bits += f" | elapsed {elapsed_total:.1f}s"
        if remaining > 0:
            timing_bits += f" | eta {eta:.1f}s"
        print(f"[{idx}/{total_categories}] {category} -> {status_msg} [{timing_bits}]")

    payload["categories"] = categories_cache
    payload["failures"] = failure_entries
    payload["generated_at"] = datetime.now(UTC).isoformat()

    cache.save_payload(payload)

    print(f"\nWrote {len(results)} recommendations to {args.output}")
    if durations:
        total_time = sum(d for _, d in durations)
        avg_time = total_time / len(durations)
        slowest_cat, slowest_time = max(durations, key=lambda item: item[1])
        print(f"Total runtime: {total_time:.1f}s (avg {avg_time:.1f}s/category; slowest {slowest_cat} {slowest_time:.1f}s)")
    if failures:
        print("Failures:")
        for category, reason in failures:
            print(f"  - {category}: {reason}")
    else:
        print("All categories processed successfully.")


if __name__ == "__main__":
    main()
