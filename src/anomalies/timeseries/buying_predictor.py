"""Optimal buying time prediction based on historical price trends."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BuyingWindow:
    """Optimal buying window for a product category."""
    
    category: str
    store: str
    best_month: int
    best_day_of_month: int
    best_date_range: str  # e.g., "mid-November" or "Nov 10-15"
    best_hour: Optional[int]
    avg_price_in_window: float
    avg_price_overall: float
    potential_savings_pct: float
    confidence: float


@dataclass(frozen=True)
class SeasonalPattern:
    """Seasonal price pattern analysis."""
    
    category: str
    store: str
    monthly_avg: dict[int, float]
    daily_avg: dict[int, float]  # Day of month (1-31)
    day_ranges: dict[str, float]  # Early/Mid/Late month averages
    trend_direction: str  # "increasing", "decreasing", "stable"
    seasonality_strength: float  # 0-1, how strong is the pattern
    peak_season: list[int]  # Months with highest prices
    low_season: list[int]  # Months with lowest prices
    best_date_ranges: list[str]  # e.g., ["mid-November", "early December"]


class OptimalBuyingTimePredictor:
    """Predict optimal times to purchase products based on historical trends."""
    
    def __init__(self, db_path: Path):
        """Initialize predictor with database path.
        
        Args:
            db_path: Path to SQLite database
        """
        self.db_path = db_path
    
    def load_historical_prices(
        self,
        category: Optional[str] = None,
        store: Optional[str] = None,
        start_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Load historical price data with temporal features.
        
        Args:
            category: Optional product category filter
            store: Optional store filter
            start_date: Optional start date (YYYY-MM-DD)
            
        Returns:
            DataFrame with prices and temporal features
        """
        import sqlite3
        
        conn = sqlite3.connect(self.db_path)
        
        query = """
            SELECT 
                collected_at,
                search_term,
                store,
                price,
                currency
            FROM listings
            WHERE price IS NOT NULL AND price > 0
        """
        params = []
        
        if category:
            query += " AND search_term = ?"
            params.append(category)
        
        if store:
            query += " AND store = ?"
            params.append(store)
        
        if start_date:
            query += " AND DATE(collected_at) >= ?"
            params.append(start_date)
        
        query += " ORDER BY collected_at"
        
        df = pd.read_sql_query(query, conn, params=params)
        df["collected_at"] = pd.to_datetime(df["collected_at"], format="mixed", errors="coerce")
        conn.close()
        
        # Drop any rows where date parsing failed
        df = df.dropna(subset=["collected_at"])
        
        # Extract temporal features
        df["year"] = df["collected_at"].dt.year
        df["month"] = df["collected_at"].dt.month
        df["day_of_month"] = df["collected_at"].dt.day
        df["day_of_week"] = df["collected_at"].dt.dayofweek  # 0=Monday, 6=Sunday
        df["week_of_year"] = df["collected_at"].dt.isocalendar().week
        df["quarter"] = df["collected_at"].dt.quarter
        
        # Add day names for readability
        day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        df["day_name"] = df["day_of_week"].apply(lambda x: day_names[x])
        
        # Add month names
        month_names = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December"
        ]
        df["month_name"] = df["month"].apply(lambda x: month_names[x - 1])
        
        return df
    
    def analyze_seasonal_patterns(
        self,
        category: str,
        store: Optional[str] = None,
    ) -> SeasonalPattern:
        """Analyze seasonal price patterns for a category.
        
        Args:
            category: Product category
            store: Optional store filter
            
        Returns:
            SeasonalPattern with insights
        """
        df = self.load_historical_prices(category=category, store=store)
        
        if df.empty:
            raise ValueError(f"No data found for category: {category}")
        
        # Monthly averages
        monthly_avg = df.groupby("month")["price"].mean().to_dict()
        
        # Day of month averages
        daily_avg = df.groupby("day_of_month")["price"].mean().to_dict()
        
        # Calculate date ranges (early/mid/late month)
        df_copy = df.copy()
        df_copy["month_period"] = df_copy["day_of_month"].apply(self._get_month_period)
        day_ranges = df_copy.groupby("month_period")["price"].mean().to_dict()
        
        # Detect trend direction
        df_sorted = df.sort_values("collected_at")
        prices_series = df_sorted["price"].values
        
        if len(prices_series) > 10:
            # Simple linear regression for trend
            x = np.arange(len(prices_series))
            coefficients = np.polyfit(x, prices_series, 1)
            slope = coefficients[0]
            
            if slope > 0.5:
                trend_direction = "increasing"
            elif slope < -0.5:
                trend_direction = "decreasing"
            else:
                trend_direction = "stable"
        else:
            trend_direction = "insufficient_data"
        
        # Calculate seasonality strength (coefficient of variation)
        monthly_prices = list(monthly_avg.values())
        if len(monthly_prices) > 0:
            cv = np.std(monthly_prices) / np.mean(monthly_prices)
            seasonality_strength = min(cv, 1.0)  # Cap at 1.0
        else:
            seasonality_strength = 0.0
        
        # Identify peak and low seasons
        sorted_months = sorted(monthly_avg.items(), key=lambda x: x[1])
        low_season = [month for month, _ in sorted_months[:3]]  # Bottom 3 months
        peak_season = [month for month, _ in sorted_months[-3:]]  # Top 3 months
        
        # Identify best date ranges
        best_date_ranges = self._identify_best_date_ranges(df, monthly_avg, daily_avg)
        
        return SeasonalPattern(
            category=category,
            store=store or "all",
            monthly_avg=monthly_avg,
            daily_avg=daily_avg,
            day_ranges=day_ranges,
            trend_direction=trend_direction,
            seasonality_strength=seasonality_strength,
            peak_season=peak_season,
            low_season=low_season,
            best_date_ranges=best_date_ranges,
        )
    
    def _get_month_period(self, day: int) -> str:
        """Classify day of month into early/mid/late period."""
        if day <= 10:
            return "early"
        elif day <= 20:
            return "mid"
        else:
            return "late"
    
    def _identify_best_date_ranges(
        self,
        df: pd.DataFrame,
        monthly_avg: dict[int, float],
        daily_avg: dict[int, float],
    ) -> list[str]:
        """Identify specific date ranges with lowest prices."""
        month_names = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December"
        ]
        
        # Find best months (top 3)
        sorted_months = sorted(monthly_avg.items(), key=lambda x: x[1])
        best_months = [month for month, _ in sorted_months[:3]]
        
        date_ranges = []
        
        for month in best_months:
            # Get data for this month
            month_df = df[df["month"] == month].copy()
            if month_df.empty:
                continue
            
            # Find best 7-day window in this month
            month_df = month_df.sort_values("day_of_month")
            prices_by_day = month_df.groupby("day_of_month")["price"].mean()
            
            if len(prices_by_day) >= 7:
                # Rolling 7-day average
                rolling_avg = prices_by_day.rolling(window=7, min_periods=3).mean()
                best_day = rolling_avg.idxmin()
                
                start_day = max(1, int(best_day) - 3)
                end_day = min(31, int(best_day) + 3)
                
                month_name = month_names[month - 1]
                date_range = f"{month_name} {start_day}-{end_day}"
                date_ranges.append(date_range)
            else:
                # Use month period classification
                month_df["period"] = month_df["day_of_month"].apply(self._get_month_period)
                period_avg = month_df.groupby("period")["price"].mean()
                if not period_avg.empty:
                    best_period = period_avg.idxmin()
                    month_name = month_names[month - 1]
                    date_ranges.append(f"{best_period}-{month_name}")
        
        return date_ranges[:3]  # Return top 3 ranges
    
    def predict_optimal_buying_window(
        self,
        category: str,
        store: Optional[str] = None,
    ) -> BuyingWindow:
        """Predict optimal buying window for a category.
        
        Args:
            category: Product category
            store: Optional store filter
            
        Returns:
            BuyingWindow with recommendations
        """
        pattern = self.analyze_seasonal_patterns(category, store)
        df = self.load_historical_prices(category=category, store=store)
        
        # Find best month
        best_month = min(pattern.monthly_avg, key=pattern.monthly_avg.get)
        best_month_price = pattern.monthly_avg[best_month]
        
        # Find best day of month
        best_day_of_month = min(pattern.daily_avg, key=pattern.daily_avg.get)
        best_day_price = pattern.daily_avg[best_day_of_month]
        
        # Calculate overall average
        overall_avg = df["price"].mean()
        
        # Calculate potential savings
        window_avg = (best_month_price + best_day_price) / 2
        savings_pct = ((overall_avg - window_avg) / overall_avg) * 100
        
        # Calculate confidence based on data quantity and seasonality
        n_observations = len(df)
        confidence = min(
            (n_observations / 100) * pattern.seasonality_strength,
            1.0
        )
        
        # Determine best day range (5-day window around best day)
        start_day = max(1, best_day_of_month - 2)
        end_day = min(31, best_day_of_month + 2)
        best_date_range = f"{start_day}-{end_day}"
        
        # Generate date range label
        month_names = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December"
        ]
        month_name = month_names[best_month - 1]
        date_range_label = f"{month_name} {best_date_range}"
        
        return BuyingWindow(
            category=category,
            store=store or "all",
            best_month=best_month,
            best_day_of_month=best_day_of_month,
            best_date_range=date_range_label,
            best_hour=None,  # Would need hourly data
            avg_price_in_window=window_avg,
            avg_price_overall=overall_avg,
            potential_savings_pct=savings_pct,
            confidence=confidence,
        )
    
    def generate_buying_calendar(
        self,
        categories: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """Generate buying calendar for all or specified categories.
        
        Args:
            categories: Optional list of categories to analyze
            
        Returns:
            DataFrame with buying recommendations
        """
        import sqlite3
        
        # Get all categories if not specified
        if categories is None:
            conn = sqlite3.connect(self.db_path)
            query = "SELECT DISTINCT search_term FROM listings WHERE price IS NOT NULL"
            df = pd.read_sql_query(query, conn)
            categories = df["search_term"].tolist()
            conn.close()
        
        # Analyze each category
        records = []
        for category in categories:
            try:
                window = self.predict_optimal_buying_window(category)
                pattern = self.analyze_seasonal_patterns(category)
                
                records.append({
                    "category": category,
                    "best_time": window.best_date_range,
                    "best_day_of_month": window.best_day_of_month,
                    "avg_price": f"${window.avg_price_overall:.2f}",
                    "best_price": f"${window.avg_price_in_window:.2f}",
                    "potential_savings": f"{window.potential_savings_pct:.1f}%",
                    "confidence": f"{window.confidence * 100:.0f}%",
                    "trend": pattern.trend_direction,
                    "seasonality": f"{pattern.seasonality_strength * 100:.0f}%",
                })
            except Exception as e:
                print(f"Warning: Could not analyze {category}: {e}")
        
        return pd.DataFrame(records)
    
    def plot_price_trends(
        self,
        category: str,
        store: Optional[str] = None,
        output_path: Optional[Path] = None,
    ):
        """Plot price trends with buying windows highlighted.
        
        Args:
            category: Product category
            store: Optional store filter
            output_path: Optional path to save plot
        """
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            raise ImportError("matplotlib and seaborn required for plotting")
        
        df = self.load_historical_prices(category=category, store=store)
        pattern = self.analyze_seasonal_patterns(category, store)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        
        # 1. Price over time
        ax = axes[0, 0]
        df_sorted = df.sort_values("collected_at")
        ax.plot(df_sorted["collected_at"], df_sorted["price"], alpha=0.5, linewidth=0.5)
        ax.plot(
            df_sorted["collected_at"],
            df_sorted["price"].rolling(window=7, center=True).mean(),
            color="red",
            linewidth=2,
            label="7-day moving avg"
        )
        ax.set_title(f"Price Trends: {category}", fontsize=14, fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price (USD)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. Monthly seasonality
        ax = axes[0, 1]
        monthly_data = [(month, price) for month, price in sorted(pattern.monthly_avg.items())]
        months, prices = zip(*monthly_data) if monthly_data else ([], [])
        
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", 
                      "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        colors = ["green" if m in pattern.low_season else "red" if m in pattern.peak_season else "gray"
                 for m in months]
        
        ax.bar(range(len(months)), prices, color=colors, alpha=0.7)
        ax.set_xticks(range(len(months)))
        ax.set_xticklabels([month_names[m - 1] for m in months], rotation=45)
        ax.set_title("Average Price by Month", fontsize=14, fontweight="bold")
        ax.set_ylabel("Average Price (USD)")
        ax.grid(True, alpha=0.3, axis="y")
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor="green", alpha=0.7, label="Best months to buy"),
            Patch(facecolor="gray", alpha=0.7, label="Average"),
            Patch(facecolor="red", alpha=0.7, label="Most expensive"),
        ]
        ax.legend(handles=legend_elements, loc="upper right")
        
        # 3. Day of month patterns
        ax = axes[1, 0]
        daily_data = [(day, price) for day, price in sorted(pattern.daily_avg.items())]
        days, prices = zip(*daily_data) if daily_data else ([], [])
        
        colors = ['green' if price == min(prices) else 'skyblue' for price in prices]
        ax.bar(days, prices, alpha=0.7, color=colors)
        ax.set_title("Average Price by Day of Month", fontsize=14, fontweight="bold")
        ax.set_xlabel("Day of Month")
        ax.set_ylabel("Average Price (USD)")
        ax.grid(True, alpha=0.3, axis="y")
        
        # Highlight best day range
        if days:
            best_day = min(daily_data, key=lambda x: x[1])[0]
            ax.axvspan(max(1, best_day-2), min(31, best_day+2), 
                      alpha=0.2, color='green', label=f'Best window (day {best_day}±2)')
            ax.legend()
        
        # 4. Price distribution
        ax = axes[1, 1]
        ax.hist(df["price"], bins=50, alpha=0.7, color="purple", edgecolor="black")
        ax.axvline(df["price"].median(), color="red", linestyle="--", 
                  linewidth=2, label=f"Median: ${df['price'].median():.2f}")
        ax.axvline(df["price"].mean(), color="orange", linestyle="--",
                  linewidth=2, label=f"Mean: ${df['price'].mean():.2f}")
        ax.set_title("Price Distribution", fontsize=14, fontweight="bold")
        ax.set_xlabel("Price (USD)")
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")
        
        plt.suptitle(
            f"{category} - Trend: {pattern.trend_direction.upper()} | "
            f"Seasonality: {pattern.seasonality_strength * 100:.0f}%",
            fontsize=16,
            fontweight="bold",
            y=1.00
        )
        
        plt.tight_layout()
        
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
        
        plt.show()


def generate_buying_guide(
    db_path: Path,
    output_dir: Path,
    categories: Optional[list[str]] = None,
) -> Path:
    """Generate comprehensive buying guide with recommendations.
    
    Args:
        db_path: Path to SQLite database
        output_dir: Output directory for report
        categories: Optional category filter
        
    Returns:
        Path to generated report
    """
    from datetime import UTC
    
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    
    predictor = OptimalBuyingTimePredictor(db_path)
    
    # Generate buying calendar
    calendar_df = predictor.generate_buying_calendar(categories)
    
    # Save calendar
    calendar_path = output_dir / f"buying_calendar_{timestamp}.csv"
    calendar_df.to_csv(calendar_path, index=False)
    
    # Generate text report
    report_path = output_dir / f"buying_guide_{timestamp}.txt"
    
    with open(report_path, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("OPTIMAL BUYING TIME GUIDE\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated: {timestamp}\n\n")
        
        f.write("BUYING CALENDAR\n")
        f.write("-" * 80 + "\n\n")
        f.write(calendar_df.to_string(index=False))
        f.write("\n\n")
        
        f.write("CATEGORY DETAILS\n")
        f.write("=" * 80 + "\n\n")
        
        for _, row in calendar_df.iterrows():
            category = row["category"]
            pattern = predictor.analyze_seasonal_patterns(category)
            
            f.write(f"\n{category.upper()}\n")
            f.write("-" * 80 + "\n")
            f.write(f"Best Time to Buy: {row['best_time']}\n")
            f.write(f"Best Day of Month: {row['best_day_of_month']}\n")
            f.write(f"Average Price: {row['avg_price']}\n")
            f.write(f"Best Window Price: {row['best_price']}\n")
            f.write(f"Potential Savings: {row['potential_savings']}\n")
            f.write(f"Price Trend: {pattern.trend_direction}\n")
            f.write(f"Seasonality Strength: {row['seasonality']}\n")
            f.write(f"Recommendation Confidence: {row['confidence']}\n\n")
            
            if pattern.best_date_ranges:
                f.write(f"Top Date Ranges: {', '.join(pattern.best_date_ranges)}\n")
            
            month_names = [
                "January", "February", "March", "April", "May", "June",
                "July", "August", "September", "October", "November", "December"
            ]
            f.write(f"Avoid buying in: {', '.join([month_names[m-1] for m in pattern.peak_season])}\n")
            f.write("\n")
    
    return report_path
