"""Time-series causality analysis for price relationships."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GrangerResult:
    """Results from Granger causality test."""
    
    source: str
    target: str
    max_lag: int
    p_values: dict[int, float]
    f_statistics: dict[int, float]
    significant_lags: list[int]
    is_causal: bool
    best_lag: Optional[int] = None


class GrangerCausalityAnalyzer:
    """Analyze causal relationships between price time-series."""
    
    def __init__(self, significance_level: float = 0.05):
        """Initialize Granger causality analyzer.
        
        Args:
            significance_level: P-value threshold for significance (default: 0.05)
        """
        self.significance_level = significance_level
    
    def test_causality(
        self,
        df: pd.DataFrame,
        source_col: str,
        target_col: str,
        max_lag: int = 7,
        date_col: str = "date",
    ) -> GrangerResult:
        """Test if source time-series Granger-causes target time-series.
        
        Args:
            df: DataFrame with time-series data
            source_col: Column name of potential cause
            target_col: Column name of effect to test
            max_lag: Maximum lag to test
            date_col: Date column for time alignment
            
        Returns:
            GrangerResult with test statistics
        """
        try:
            from statsmodels.tsa.stattools import grangercausalitytests
        except ImportError:
            raise ImportError(
                "statsmodels is required for Granger causality tests. "
                "Install with: pip install statsmodels"
            )
        
        # Prepare data
        working = df[[date_col, source_col, target_col]].copy()
        working = working.sort_values(date_col)
        working = working.dropna()
        
        if len(working) < max_lag + 10:
            raise ValueError(
                f"Insufficient data for Granger test. Need at least {max_lag + 10} observations, "
                f"got {len(working)}"
            )
        
        # Run Granger causality test
        data = working[[target_col, source_col]].values
        results = grangercausalitytests(data, maxlag=max_lag, verbose=False)
        
        # Extract statistics
        p_values = {}
        f_statistics = {}
        significant_lags = []
        
        for lag in range(1, max_lag + 1):
            # Get F-test results (ssr_ftest)
            f_stat = results[lag][0]['ssr_ftest'][0]
            p_value = results[lag][0]['ssr_ftest'][1]
            
            p_values[lag] = p_value
            f_statistics[lag] = f_stat
            
            if p_value < self.significance_level:
                significant_lags.append(lag)
        
        # Determine if causal relationship exists
        is_causal = len(significant_lags) > 0
        best_lag = min(significant_lags) if significant_lags else None
        
        return GrangerResult(
            source=source_col,
            target=target_col,
            max_lag=max_lag,
            p_values=p_values,
            f_statistics=f_statistics,
            significant_lags=significant_lags,
            is_causal=is_causal,
            best_lag=best_lag,
        )
    
    def test_cross_platform_causality(
        self,
        df: pd.DataFrame,
        product_category: str,
        max_lag: int = 7,
    ) -> dict[str, GrangerResult]:
        """Test price causality between marketplaces for a product category.
        
        Args:
            df: DataFrame with columns: date, store, search_term, avg_price
            product_category: Product category to analyze
            max_lag: Maximum lag to test
            
        Returns:
            Dictionary mapping relationship to GrangerResult
        """
        # Filter to specific category
        category_df = df[df["search_term"] == product_category].copy()
        
        # Pivot to get price columns per store
        price_pivot = category_df.pivot_table(
            index="date",
            columns="store",
            values="avg_price",
            aggfunc="mean"
        ).reset_index()
        
        # Ensure we have at least 2 stores
        stores = [col for col in price_pivot.columns if col != "date"]
        if len(stores) < 2:
            raise ValueError(f"Need at least 2 stores, found {len(stores)}")
        
        # Interpolate missing values
        for store in stores:
            price_pivot[store] = price_pivot[store].interpolate(method="linear")
        
        # Drop any remaining NaN rows
        price_pivot = price_pivot.dropna()
        
        if len(price_pivot) < max_lag + 10:
            raise ValueError(f"Insufficient data after cleaning: {len(price_pivot)} rows")
        
        # Test all pairwise relationships
        results = {}
        for source in stores:
            for target in stores:
                if source == target:
                    continue
                
                try:
                    result = self.test_causality(
                        price_pivot,
                        source_col=source,
                        target_col=target,
                        max_lag=max_lag,
                        date_col="date",
                    )
                    key = f"{source} → {target}"
                    results[key] = result
                except Exception as e:
                    print(f"Warning: Could not test {source} → {target}: {e}")
        
        return results
    
    def summarize_causality(self, result: GrangerResult) -> str:
        """Generate human-readable summary of causality test.
        
        Args:
            result: GrangerResult from test
            
        Returns:
            Formatted summary string
        """
        summary = []
        summary.append(f"Granger Causality Test: {result.source} → {result.target}")
        summary.append("=" * 70)
        
        if result.is_causal:
            summary.append(f"✅ CAUSAL RELATIONSHIP DETECTED")
            summary.append(f"   Best lag: {result.best_lag} days")
            summary.append(f"   Significant lags: {result.significant_lags}")
            summary.append(f"\n   Interpretation: Price changes in {result.source} predict")
            summary.append(f"   price changes in {result.target} {result.best_lag} days later.")
        else:
            summary.append(f"❌ NO CAUSAL RELATIONSHIP")
            summary.append(f"   Price changes in {result.source} do NOT predict")
            summary.append(f"   price changes in {result.target}.")
        
        summary.append(f"\nTest Statistics (α = {self.significance_level}):")
        summary.append("-" * 70)
        summary.append(f"{'Lag':>5} | {'F-Statistic':>12} | {'P-Value':>10} | {'Significant':>12}")
        summary.append("-" * 70)
        
        for lag in sorted(result.p_values.keys()):
            p_val = result.p_values[lag]
            f_stat = result.f_statistics[lag]
            sig = "✓" if p_val < self.significance_level else "✗"
            summary.append(f"{lag:5d} | {f_stat:12.4f} | {p_val:10.6f} | {sig:>12}")
        
        return "\n".join(summary)


class CrossPlatformAnalyzer:
    """Analyze price relationships and arbitrage opportunities across platforms."""
    
    def __init__(self, db_path: Path):
        """Initialize analyzer with SQLite database.
        
        Args:
            db_path: Path to SQLite database
        """
        self.db_path = db_path
    
    def load_daily_prices(self, start_date: Optional[str] = None) -> pd.DataFrame:
        """Load daily average prices by category and store.
        
        Args:
            start_date: Optional start date filter (YYYY-MM-DD)
            
        Returns:
            DataFrame with columns: date, search_term, store, avg_price, count
        """
        import sqlite3
        
        conn = sqlite3.connect(self.db_path)
        
        query = """
            SELECT 
                DATE(collected_at) as date,
                search_term,
                store,
                AVG(price) as avg_price,
                COUNT(*) as count
            FROM listings
            WHERE price IS NOT NULL AND price > 0
        """
        
        if start_date:
            query += f" AND DATE(collected_at) >= '{start_date}'"
        
        query += """
            GROUP BY DATE(collected_at), search_term, store
            ORDER BY date, search_term, store
        """
        
        df = pd.read_sql_query(query, conn)
        df["date"] = pd.to_datetime(df["date"])
        conn.close()
        
        return df
    
    def analyze_all_causality(
        self,
        max_lag: int = 7,
        min_observations: int = 30,
    ) -> dict[str, dict[str, GrangerResult]]:
        """Analyze Granger causality for all product categories.
        
        Args:
            max_lag: Maximum lag to test
            min_observations: Minimum observations needed per category
            
        Returns:
            Nested dict: {category: {relationship: GrangerResult}}
        """
        df = self.load_daily_prices()
        analyzer = GrangerCausalityAnalyzer()
        
        # Get categories with sufficient data
        category_counts = df.groupby("search_term").size()
        valid_categories = category_counts[category_counts >= min_observations].index
        
        all_results = {}
        for category in valid_categories:
            try:
                results = analyzer.test_cross_platform_causality(
                    df,
                    product_category=category,
                    max_lag=max_lag,
                )
                if results:
                    all_results[category] = results
            except Exception as e:
                print(f"Warning: Could not analyze {category}: {e}")
        
        return all_results
    
    def detect_lead_lag_relationships(
        self,
        results: dict[str, dict[str, GrangerResult]],
    ) -> pd.DataFrame:
        """Identify which platform leads and which lags in price changes.
        
        Args:
            results: Results from analyze_all_causality
            
        Returns:
            DataFrame summarizing lead-lag relationships
        """
        records = []
        
        for category, relationships in results.items():
            for relationship, result in relationships.items():
                if result.is_causal:
                    records.append({
                        "category": category,
                        "leader": result.source,
                        "follower": result.target,
                        "lag_days": result.best_lag,
                        "p_value": result.p_values[result.best_lag],
                        "f_statistic": result.f_statistics[result.best_lag],
                    })
        
        return pd.DataFrame(records)


def generate_causality_report(
    db_path: Path,
    output_dir: Path,
    max_lag: int = 7,
) -> Path:
    """Generate comprehensive Granger causality report.
    
    Args:
        db_path: Path to SQLite database
        output_dir: Directory for output files
        max_lag: Maximum lag to test
        
    Returns:
        Path to summary report
    """
    from datetime import UTC, datetime
    
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    
    # Run analysis
    analyzer = CrossPlatformAnalyzer(db_path)
    all_results = analyzer.analyze_all_causality(max_lag=max_lag)
    lead_lag_df = analyzer.detect_lead_lag_relationships(all_results)
    
    # Save lead-lag relationships
    lead_lag_path = output_dir / f"lead_lag_relationships_{timestamp}.csv"
    lead_lag_df.to_csv(lead_lag_path, index=False)
    
    # Generate text report
    report_path = output_dir / f"granger_causality_report_{timestamp}.txt"
    
    with open(report_path, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("GRANGER CAUSALITY ANALYSIS REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated: {timestamp}\n")
        f.write(f"Max Lag Tested: {max_lag} days\n\n")
        
        f.write("SUMMARY OF LEAD-LAG RELATIONSHIPS\n")
        f.write("-" * 80 + "\n\n")
        
        if lead_lag_df.empty:
            f.write("No significant causal relationships detected.\n\n")
        else:
            f.write(f"Found {len(lead_lag_df)} causal relationships:\n\n")
            f.write(lead_lag_df.to_string(index=False))
            f.write("\n\n")
        
        f.write("DETAILED RESULTS BY CATEGORY\n")
        f.write("=" * 80 + "\n\n")
        
        granger_analyzer = GrangerCausalityAnalyzer()
        for category, relationships in all_results.items():
            f.write(f"\n{'='*80}\n")
            f.write(f"Category: {category}\n")
            f.write(f"{'='*80}\n\n")
            
            for relationship, result in relationships.items():
                summary = granger_analyzer.summarize_causality(result)
                f.write(summary + "\n\n")
    
    return report_path
