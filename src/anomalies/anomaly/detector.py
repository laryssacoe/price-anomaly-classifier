"""Core anomaly detection methods for price listings."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats


class DetectionMethod(str, Enum):
    """Available anomaly detection methods."""

    ZSCORE = "zscore"
    MAD = "mad"  # Median Absolute Deviation
    IQR = "iqr"  # Interquartile Range
    ISOLATION_FOREST = "isolation_forest"
    COMBINED = "combined"  # Ensemble of multiple methods


@dataclass(frozen=True)
class AnomalyDetectionConfig:
    """Configuration for anomaly detection."""

    zscore_threshold: float = 3.0
    mad_threshold: float = 3.5
    iqr_multiplier: float = 1.5
    isolation_contamination: float = 0.05
    group_by: list[str] | None = None  # Group anomalies by these columns (e.g., ['search_term', 'store'])


class AnomalyDetector:
    """Detect price anomalies using statistical methods."""

    def __init__(self, config: Optional[AnomalyDetectionConfig] = None):
        """Initialize the anomaly detector.

        Args:
            config: Detection configuration. Uses defaults if None.
        """
        self.config = config or AnomalyDetectionConfig()

    def detect(
        self,
        df: pd.DataFrame,
        method: DetectionMethod = DetectionMethod.COMBINED,
        price_column: str = "price",
    ) -> pd.DataFrame:
        """Detect anomalies in the dataset.

        Args:
            df: DataFrame with price listings
            method: Detection method to use
            price_column: Name of the price column

        Returns:
            DataFrame with anomaly scores and flags added
        """
        if df.empty:
            return df

        working = df.copy()

        # Ensure price is numeric
        working[price_column] = pd.to_numeric(working[price_column], errors="coerce")
        working = working.dropna(subset=[price_column])

        if working.empty:
            return working

        # Group-based detection or global
        if self.config.group_by:
            working = self._detect_grouped(working, method, price_column)
        else:
            working = self._detect_global(working, method, price_column)

        return working

    def _detect_grouped(
        self, df: pd.DataFrame, method: DetectionMethod, price_column: str
    ) -> pd.DataFrame:
        """Detect anomalies within groups."""
        group_cols = [col for col in self.config.group_by if col in df.columns]
        if not group_cols:
            return self._detect_global(df, method, price_column)

        def apply_detection(group):
            return self._detect_global(group, method, price_column)

        return df.groupby(group_cols, group_keys=False).apply(apply_detection)

    def _detect_global(
        self, df: pd.DataFrame, method: DetectionMethod, price_column: str
    ) -> pd.DataFrame:
        """Detect anomalies globally across the dataset."""
        if method == DetectionMethod.ZSCORE:
            return self._zscore_detection(df, price_column)
        elif method == DetectionMethod.MAD:
            return self._mad_detection(df, price_column)
        elif method == DetectionMethod.IQR:
            return self._iqr_detection(df, price_column)
        elif method == DetectionMethod.ISOLATION_FOREST:
            return self._isolation_forest_detection(df, price_column)
        elif method == DetectionMethod.COMBINED:
            return self._combined_detection(df, price_column)
        else:
            raise ValueError(f"Unknown detection method: {method}")

    def _zscore_detection(self, df: pd.DataFrame, price_column: str) -> pd.DataFrame:
        """Z-score based anomaly detection."""
        prices = df[price_column]
        mean = prices.mean()
        std = prices.std()

        if std == 0:
            df["zscore"] = 0.0
            df["zscore_anomaly"] = False
        else:
            df["zscore"] = (prices - mean) / std
            df["zscore_anomaly"] = df["zscore"].abs() > self.config.zscore_threshold

        return df

    def _mad_detection(self, df: pd.DataFrame, price_column: str) -> pd.DataFrame:
        """Median Absolute Deviation based anomaly detection."""
        prices = df[price_column]
        median = prices.median()
        mad = np.median(np.abs(prices - median))

        if mad == 0:
            df["mad_score"] = 0.0
            df["mad_anomaly"] = False
        else:
            # Scale factor for normal distribution
            mad_scaled = mad * 1.4826
            df["mad_score"] = np.abs(prices - median) / mad_scaled
            df["mad_anomaly"] = df["mad_score"] > self.config.mad_threshold

        return df

    def _iqr_detection(self, df: pd.DataFrame, price_column: str) -> pd.DataFrame:
        """Interquartile Range based anomaly detection."""
        prices = df[price_column]
        q1 = prices.quantile(0.25)
        q3 = prices.quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            df["iqr_lower"] = q1
            df["iqr_upper"] = q3
            df["iqr_anomaly"] = False
        else:
            lower_bound = q1 - self.config.iqr_multiplier * iqr
            upper_bound = q3 + self.config.iqr_multiplier * iqr
            df["iqr_lower"] = lower_bound
            df["iqr_upper"] = upper_bound
            df["iqr_anomaly"] = (prices < lower_bound) | (prices > upper_bound)

        return df

    def _isolation_forest_detection(self, df: pd.DataFrame, price_column: str) -> pd.DataFrame:
        """Isolation Forest based anomaly detection."""
        try:
            from sklearn.ensemble import IsolationForest

            prices = df[[price_column]].values
            
            if len(prices) < 10:
                # Too few samples for Isolation Forest
                df["isolation_score"] = 0.0
                df["isolation_anomaly"] = False
                return df

            iso_forest = IsolationForest(
                contamination=self.config.isolation_contamination,
                random_state=42,
                n_estimators=100,
            )
            predictions = iso_forest.fit_predict(prices)
            scores = iso_forest.score_samples(prices)

            df["isolation_score"] = -scores  # Negate so higher = more anomalous
            df["isolation_anomaly"] = predictions == -1

        except ImportError:
            # sklearn not available, skip this method
            df["isolation_score"] = 0.0
            df["isolation_anomaly"] = False

        return df

    def _combined_detection(self, df: pd.DataFrame, price_column: str) -> pd.DataFrame:
        """Combined ensemble detection using multiple methods."""
        # Apply all methods
        df = self._zscore_detection(df, price_column)
        df = self._mad_detection(df, price_column)
        df = self._iqr_detection(df, price_column)
        df = self._isolation_forest_detection(df, price_column)

        # Normalize scores to 0-1 range
        for score_col in ["zscore", "mad_score", "isolation_score"]:
            if score_col in df.columns and df[score_col].max() > 0:
                df[f"{score_col}_normalized"] = df[score_col].abs() / df[score_col].abs().max()
            else:
                df[f"{score_col}_normalized"] = 0.0

        # Weighted ensemble score
        weights = {
            "zscore_normalized": 0.25,
            "mad_score_normalized": 0.35,
            "isolation_score_normalized": 0.40,
        }

        df["combined_score"] = sum(
            df[col] * weight for col, weight in weights.items() if col in df.columns
        )

        # Flag as anomaly if multiple methods agree
        anomaly_votes = sum(
            df[col].astype(int)
            for col in ["zscore_anomaly", "mad_anomaly", "iqr_anomaly", "isolation_anomaly"]
            if col in df.columns
        )
        df["combined_anomaly"] = anomaly_votes >= 2  # At least 2 methods agree

        return df

    def get_anomaly_summary(self, df: pd.DataFrame, method: DetectionMethod) -> dict:
        """Get summary statistics about detected anomalies.

        Args:
            df: DataFrame with anomaly detection results
            method: Detection method used

        Returns:
            Dictionary with summary statistics
        """
        if method == DetectionMethod.COMBINED:
            anomaly_col = "combined_anomaly"
            score_col = "combined_score"
        else:
            anomaly_col = f"{method.value}_anomaly"
            score_col = method.value if method.value in df.columns else f"{method.value}_score"

        if anomaly_col not in df.columns:
            return {}

        total = len(df)
        anomalies = df[anomaly_col].sum()

        summary = {
            "total_listings": total,
            "anomalies_detected": int(anomalies),
            "anomaly_rate": float(anomalies / total * 100) if total > 0 else 0.0,
            "method": method.value,
        }

        if score_col in df.columns:
            summary["avg_score"] = float(df[score_col].mean())
            summary["max_score"] = float(df[score_col].max())
            summary["min_score"] = float(df[score_col].min())

        return summary
