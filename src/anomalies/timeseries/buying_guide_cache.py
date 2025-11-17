"""Lightweight helpers for persisting ML buying guide recommendations."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any, Optional

from .ml_buying_predictor import MLBuyingWindow


def window_to_payload(window: MLBuyingWindow, *, timestamp: datetime | None = None) -> dict[str, Any]:
    """Convert an MLBuyingWindow instance into a JSON-serializable dict."""
    recorded_at = timestamp or datetime.now(UTC)
    return {
        "category": window.category,
        "best_time": window.optimal_buying_date,
        "best_day_of_month": window.optimal_buying_day_of_month,
        "current_price": float(window.current_avg_price),
        "predicted_min_price": float(window.predicted_min_price),
        "potential_savings_pct": float(window.potential_savings_pct),
        "confidence": float(window.confidence_score * 100.0),
        "trend": window.trend,
        "ml_trained": bool(window.model_trained),
        "forecast_horizon_days": window.forecast_horizon_days,
        "predicted_prices": [float(p) for p in window.predicted_prices],
        "predicted_dates": [str(p) for p in window.predicted_dates],
        "top_buy_dates": list(window.top_buy_dates),
        "best_months": list(window.best_months),
        "model_updated_at": recorded_at.isoformat(),
    }


class BuyingGuideCache:
    """Atomic reader/writer for buying guide cache JSON files."""

    def __init__(self, path: str | Path, *, lock: Optional[Lock] = None):
        self.path = Path(path)
        self._lock = lock

    @staticmethod
    def default_payload(forecast_days: int | None = None) -> dict[str, Any]:
        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "forecast_horizon_days": forecast_days,
            "categories": {},
            "failures": [],
        }

    def load(self) -> dict[str, Any] | None:
        try:
            with self.path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except FileNotFoundError:
            return None
        except json.JSONDecodeError:
            return None

    def _write(self, payload: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        tmp_path.replace(self.path)

    def _with_lock(self, fn):
        if self._lock is None:
            return fn()
        with self._lock:
            return fn()

    def list_categories(self) -> list[str]:
        payload = self.load()
        if not payload:
            return []
        categories = payload.get("categories", {})
        return sorted(categories.keys())

    def upsert_recommendation(self, window: MLBuyingWindow) -> dict[str, Any]:
        """Persist/replace a single category recommendation and return the payload."""

        def _update() -> dict[str, Any]:
            payload = self.load() or self.default_payload(window.forecast_horizon_days)
            payload.setdefault("categories", {})
            payload.setdefault("failures", [])
            payload["forecast_horizon_days"] = window.forecast_horizon_days
            payload["generated_at"] = datetime.now(UTC).isoformat()
            record = window_to_payload(window)
            payload["categories"][window.category] = record
            payload["failures"] = [
                failure for failure in payload["failures"] if failure.get("category") != window.category
            ]
            self._write(payload)
            return record

        return self._with_lock(_update)

    def record_failure(self, category: str, error: str) -> dict[str, Any]:
        """Track a failure entry for visibility (used when model training fails)."""

        def _update() -> dict[str, Any]:
            payload = self.load() or self.default_payload()
            payload.setdefault("categories", {})
            payload.setdefault("failures", [])
            payload["failures"] = [
                failure for failure in payload["failures"] if failure.get("category") != category
            ]
            failure_entry = {
                "category": category,
                "error": error,
                "timestamp": datetime.now(UTC).isoformat(),
            }
            payload["failures"].append(failure_entry)
            self._write(payload)
            return failure_entry

        return self._with_lock(_update)

    def save_payload(self, payload: dict[str, Any]) -> None:
        """Atomically replace the cache contents with the provided payload."""
        self._with_lock(lambda: self._write(payload))


__all__ = ["BuyingGuideCache", "window_to_payload"]
