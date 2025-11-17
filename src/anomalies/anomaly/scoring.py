"""Anomaly scoring and ranking for price listings."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from .detector import AnomalyDetector, AnomalyDetectionConfig, DetectionMethod


@dataclass(frozen=True)
class AnomalyResult:
    """Results from anomaly scoring."""

    scored_df: pd.DataFrame
    top_anomalies: pd.DataFrame
    summary: dict
    output_path: Optional[Path] = None


class AnomalyScorer:
    """Score and rank price anomalies across the dataset."""

    def __init__(
        self,
        method: DetectionMethod = DetectionMethod.COMBINED,
        config: Optional[AnomalyDetectionConfig] = None,
    ):
        """Initialize the anomaly scorer.

        Args:
            method: Detection method to use
            config: Detection configuration
        """
        self.method = method
        self.detector = AnomalyDetector(config)

    def score_from_sqlite(
        self, db_path: Path, top_k: int = 20, save_to: Optional[Path] = None
    ) -> AnomalyResult:
        """Score anomalies from SQLite database.

        Args:
            db_path: Path to SQLite database
            top_k: Number of top anomalies to return
            save_to: Optional path to save results CSV

        Returns:
            AnomalyResult with scored data and top anomalies
        """
        import sqlite3

        conn = sqlite3.connect(db_path)
        query = """
            SELECT 
                product_id,
                name,
                price,
                store,
                search_term,
                url,
                collected_at,
                currency
            FROM listings
            WHERE price IS NOT NULL AND price > 0
        """
        df = pd.read_sql_query(query, conn)
        conn.close()

        return self.score_dataframe(df, top_k=top_k, save_to=save_to)

    def score_from_csv(
        self, csv_paths: list[Path], top_k: int = 20, save_to: Optional[Path] = None
    ) -> AnomalyResult:
        """Score anomalies from CSV files.

        Args:
            csv_paths: List of CSV file paths
            top_k: Number of top anomalies to return
            save_to: Optional path to save results CSV

        Returns:
            AnomalyResult with scored data and top anomalies
        """
        frames = [pd.read_csv(path) for path in csv_paths]
        df = pd.concat(frames, ignore_index=True)
        return self.score_dataframe(df, top_k=top_k, save_to=save_to)

    def score_dataframe(
        self, df: pd.DataFrame, top_k: int = 20, save_to: Optional[Path] = None
    ) -> AnomalyResult:
        """Score anomalies in a DataFrame.

        Args:
            df: DataFrame with price listings
            top_k: Number of top anomalies to return
            save_to: Optional path to save results CSV

        Returns:
            AnomalyResult with scored data and top anomalies
        """
        if df.empty:
            empty_result = AnomalyResult(
                scored_df=df,
                top_anomalies=df,
                summary={"total_listings": 0, "anomalies_detected": 0},
            )
            return empty_result

        # Normalize column names
        df = self._normalize_columns(df)

        # Detect anomalies
        scored_df = self.detector.detect(df, method=self.method, price_column="price")

        # Get summary
        summary = self.detector.get_anomaly_summary(scored_df, self.method)

        # Extract top anomalies
        top_anomalies = self._extract_top_anomalies(scored_df, top_k)

        # Save if requested
        output_path = None
        if save_to:
            save_to.parent.mkdir(parents=True, exist_ok=True)
            scored_df.to_csv(save_to, index=False)
            output_path = save_to

        return AnomalyResult(
            scored_df=scored_df,
            top_anomalies=top_anomalies,
            summary=summary,
            output_path=output_path,
        )

    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize column names and data types."""
        working = df.copy()

        # Ensure required columns exist
        if "price" not in working.columns:
            raise ValueError("DataFrame must have a 'price' column")

        # Normalize data types
        working["price"] = pd.to_numeric(working["price"], errors="coerce")

        # Optional columns with defaults
        if "store" not in working.columns:
            working["store"] = "unknown"
        if "search_term" not in working.columns:
            working["search_term"] = ""
        if "name" not in working.columns:
            working["name"] = ""
        if "product_id" not in working.columns:
            working["product_id"] = ""

        # Clean string columns
        for col in ["store", "search_term", "name", "product_id"]:
            if col in working.columns:
                working[col] = working[col].fillna("").astype(str)

        # Parse timestamp if available
        if "collected_at" in working.columns:
            working["collected_at"] = pd.to_datetime(working["collected_at"], errors="coerce")

        return working

    def _extract_top_anomalies(self, df: pd.DataFrame, top_k: int) -> pd.DataFrame:
        """Extract top K anomalies based on the detection method."""
        if df.empty:
            return df

        # Determine the score column based on method
        if self.method == DetectionMethod.COMBINED:
            score_col = "combined_score"
            anomaly_col = "combined_anomaly"
        else:
            score_col = f"{self.method.value}_score" if f"{self.method.value}_score" in df.columns else self.method.value
            anomaly_col = f"{self.method.value}_anomaly"

        # Filter to only anomalies
        if anomaly_col in df.columns:
            anomalies = df[df[anomaly_col] == True].copy()
        else:
            anomalies = df.copy()

        if anomalies.empty:
            return anomalies

        # Sort by score
        if score_col in anomalies.columns:
            anomalies = anomalies.sort_values(score_col, ascending=False)

        # Select top K
        top_k_anomalies = anomalies.head(top_k)

        # Select relevant columns for display
        display_cols = [
            "name",
            "price",
            "store",
            "search_term",
            score_col,
            anomaly_col,
            "url",
            "collected_at",
        ]
        display_cols = [col for col in display_cols if col in top_k_anomalies.columns]

        return top_k_anomalies[display_cols].reset_index(drop=True)

    def score_and_save(
        self,
        data_dir: Path,
        output_dir: Path,
        top_k: int = 20,
        use_sqlite: bool = True,
    ) -> AnomalyResult:
        """Score anomalies and save results to output directory.

        Args:
            data_dir: Directory containing data (SQLite or CSV files)
            output_dir: Directory to save results
            top_k: Number of top anomalies to return
            use_sqlite: Whether to use SQLite database (True) or CSV files (False)

        Returns:
            AnomalyResult with scored data and top anomalies
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        output_file = output_dir / f"anomaly_scores_{timestamp}.csv"

        if use_sqlite:
            db_path = data_dir / "listings.sqlite"
            if not db_path.exists():
                raise FileNotFoundError(f"SQLite database not found: {db_path}")
            result = self.score_from_sqlite(db_path, top_k=top_k, save_to=output_file)
        else:
            csv_files = list(data_dir.glob("raw_listings_*.csv"))
            if not csv_files:
                raise FileNotFoundError(f"No CSV files found in {data_dir}")
            result = self.score_from_csv(csv_files, top_k=top_k, save_to=output_file)

        # Also save top anomalies separately
        top_anomalies_file = output_dir / f"top_anomalies_{timestamp}.csv"
        result.top_anomalies.to_csv(top_anomalies_file, index=False)

        return result
