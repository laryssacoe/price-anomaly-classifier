"""Machine Learning-based Optimal Buying Time Predictor.

Uses LSTM neural networks to forecast future prices and recommend
optimal buying times based on predicted price movements.
"""

from __future__ import annotations

import pickle
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from calendar import month_name
from collections import defaultdict

from sklearn.preprocessing import MinMaxScaler

from ..config import Settings, SiteConfig
from ..pipeline import run_scrape


@dataclass
class MLBuyingWindow:
    """ML-based buying window recommendation."""
    
    category: str
    forecast_horizon_days: int
    predicted_prices: list[float]
    predicted_dates: list[str]
    optimal_buying_date: str
    optimal_buying_day_of_month: int
    current_avg_price: float
    predicted_min_price: float
    potential_savings_pct: float
    confidence_score: float
    trend: str  # "decreasing", "increasing", "stable"
    model_trained: bool
    top_buy_dates: list[str]
    best_months: list[str]
    

class MLBuyingTimePredictor:
    """ML-based predictor for optimal buying times using LSTM forecasting."""
    
    def __init__(
        self,
        db_path: str | Path,
        forecast_days: int = 30,
        *,
        sequence_length: int = 14,
        auto_scrape_on_insufficient: bool = True,
        scrape_max_listings: int = 60,
    ):
        """Initialize ML buying time predictor.
        
        Args:
            db_path: Path to SQLite database
            forecast_days: Number of days to forecast into the future
            sequence_length: Number of historical days fed into the LSTM per prediction
        """
        self.db_path = Path(db_path)
        self.forecast_days = forecast_days
        self.models: dict[str, nn.Module] = {}  # Cache trained models per category
        self.scalers: dict[str, MinMaxScaler] = {}  # Cache scalers per category
        self._category_labels: dict[str, str] = {}
        self.sequence_length = max(5, int(sequence_length))  # Use N days of history to predict
        # Training defaults tuned for web requests
        self.default_epochs = 6  # Interpreted as max_iter multiplier for MLP
        self.default_validation_split = 0.2
        self.max_fit_seconds = 12  # Hard cap per fit to keep API responsive
        self.max_training_days = 120  # Trim history to speed up training
        # Auto-scrape behavior
        self.auto_scrape_on_insufficient = auto_scrape_on_insufficient
        self.scrape_max_listings = scrape_max_listings
        # Model cache directory (survives reloads)
        self.model_dir = self.db_path.parent / "ml_models"
        self.model_dir.mkdir(parents=True, exist_ok=True)
        # Load any existing cached models/scalers
        self._load_cached_models()

    def _safe_name(self, category: str) -> str:
        s = category.strip().lower().replace(" ", "_")
        return re.sub(r"[^a-z0-9_\-]", "", s)

    def _category_key(self, category: str) -> str:
        return re.sub(r"\s+", " ", category.strip()).lower()

    def _model_paths(self, category: str) -> tuple[Path, Path]:
        base = self._safe_name(category)
        return (self.model_dir / f"{base}.mlp.pkl", self.model_dir / f"{base}.scaler.pkl")

    def _save_model_and_scaler(self, category: str) -> None:
        try:
            key = self._category_key(category)
            model = self.models.get(key)
            scaler = self.scalers.get(key)
            if model is None or scaler is None:
                return
            model_path, scaler_path = self._model_paths(category)
            with open(model_path, "wb") as f:
                pickle.dump(model, f)
            with open(scaler_path, "wb") as f:
                pickle.dump(scaler, f)
            print(f"[ML][CACHE] Saved model+scaler for '{category}' -> {model_path.name}")
        except Exception as e:
            print(f"[ML][CACHE] Failed to save model for {category}: {e}")

    def _load_cached_models(self) -> None:
        try:
            for model_file in self.model_dir.glob("*.mlp.pkl"):
                category_safe = model_file.stem.replace(".mlp", "")
                scaler_file = self.model_dir / f"{category_safe}.scaler.pkl"
                category_label = category_safe.replace("_", " ").strip()
                key = self._category_key(category_label)
                try:
                    with open(model_file, "rb") as f:
                        model = pickle.load(f)
                    scaler = None
                    if scaler_file.exists():
                        with open(scaler_file, "rb") as f:
                            scaler = pickle.load(f)
                    if scaler is None:
                        continue
                    self.models[key] = model
                    self.scalers[key] = scaler
                    self._category_labels[key] = category_label
                    print(f"[ML][CACHE] Loaded cached model for '{category_label}'")
                except Exception as exc:  # noqa: BLE001
                    print(f"[ML][CACHE] Failed to load cached model {model_file.name}: {exc}")

            # Legacy Keras models (pre-refactor) are no longer used, but we warn once.
            legacy = list(self.model_dir.glob("*.keras"))
            if legacy:
                print(
                    "[ML][CACHE] Legacy TensorFlow models detected. "
                    "Re-run training to regenerate fast MLP models."
                )
        except Exception:
            pass

    def list_cached_categories(self) -> list[str]:
        cats = set(self._category_labels.values())
        for model_file in self.model_dir.glob("*.mlp.pkl"):
            name = model_file.stem.replace(".mlp", "").replace("_", " ").strip()
            cats.add(name)
        return sorted(cats)

    def _auto_scrape_category(self, category: str) -> None:
        """Trigger a quick scrape for the given category and persist to SQLite.
        
        Uses all enabled scrapers with the category as search_term and a capped
        max_listings to keep request latency reasonable for web usage.
        """
        try:
            print(f"[ML][SCRAPE] Insufficient data for '{category}'. Triggering quick scrape (max_listings={self.scrape_max_listings})...")
            # Build settings overriding search_term and max_listings
            store_configs = [
                SiteConfig(name="amazon", search_term=category, max_listings=self.scrape_max_listings),
                SiteConfig(name="ebay", search_term=category, max_listings=self.scrape_max_listings),
                SiteConfig(name="etsy", search_term=category, max_listings=self.scrape_max_listings),
            ]
            settings = Settings(store_configs=store_configs)
            artifacts = run_scrape(settings=settings, persist=True, raise_on_empty=False)
            print(f"[ML][SCRAPE] Scrape complete for '{category}'. Rows: {len(artifacts.dataframe.index)}")
        except Exception as scrape_exc:
            print(f"[ML][SCRAPE] Scrape failed for '{category}': {scrape_exc}")
        
    def _load_category_data(self, category: str) -> pd.DataFrame:
        """Load price history for a category."""
        conn = sqlite3.connect(self.db_path)
        query = """
            SELECT 
                collected_at,
                price,
                store,
                name
            FROM listings
            WHERE search_term = ? 
                AND price IS NOT NULL
            ORDER BY collected_at
        """
        df = pd.read_sql_query(query, conn, params=(category,))
        conn.close()
        
        if df.empty:
            return df
        
        # Convert to datetime robustly; coerce any malformed entries
        df['collected_at'] = pd.to_datetime(df['collected_at'], errors='coerce')
        # Drop rows where timestamp could not be parsed (e.g., bare time strings)
        df = df.dropna(subset=['collected_at'])
        
        # Aggregate to daily average prices
        daily_df = df.groupby(df['collected_at'].dt.date).agg({
            'price': 'mean'
        }).reset_index()
        daily_df.columns = ['date', 'price']
        # Ensure date column is proper Timestamp (date-only semantics)
        daily_df['date'] = pd.to_datetime(daily_df['date'], errors='coerce')
        daily_df = daily_df.dropna(subset=['date'])
        daily_df['date'] = daily_df['date'].dt.normalize()
        daily_df = daily_df.sort_values('date')
        
        return daily_df
        
    def _prepare_sequences(self, prices: np.ndarray, seq_length: int):
        """Prepare sequences for LSTM training."""
        X, y = [], []
        for i in range(len(prices) - seq_length):
            X.append(prices[i:i + seq_length])
            y.append(prices[i + seq_length])
        return np.array(X), np.array(y)

    class _PriceForecaster(nn.Module):
        """Compact LSTM forecaster implemented in PyTorch."""

        def __init__(self, hidden_size: int = 32):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=1,
                hidden_size=hidden_size,
                num_layers=2,
                batch_first=True,
                dropout=0.2,
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_size, 16),
                nn.ReLU(),
                nn.Linear(16, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
            out, _ = self.lstm(x)
            last = out[:, -1, :]
            return self.head(last)
        
    def train_model_for_category(
        self,
        category: str,
        epochs: int = 50,
        validation_split: float = 0.2,
    ) -> tuple[float, float]:
        """Train PyTorch LSTM model for a specific category."""
        df = self._load_category_data(category)
        if df.empty and self.auto_scrape_on_insufficient:
            self._auto_scrape_category(category)
            df = self._load_category_data(category)

        max_days = getattr(self, "max_training_days", 180)
        if not df.empty and len(df) > max_days:
            df = df.tail(max_days).reset_index(drop=True)

        if len(df) < self.sequence_length + 10:
            raise ValueError(
                f"Not enough data for {category}. "
                f"Need at least {self.sequence_length + 10} days, got {len(df)}"
            )

        scaler = MinMaxScaler()
        prices = df["price"].values.reshape(-1, 1)
        prices_scaled = scaler.fit_transform(prices)

        X, y = self._prepare_sequences(prices_scaled.flatten(), self.sequence_length)
        X = X.reshape((X.shape[0], X.shape[1], 1))

        val_split = max(0.05, min(0.4, validation_split))
        split_idx = max(1, int(len(X) * (1 - val_split)))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        if len(X_val) == 0:
            X_val = X_train[-1:]
            y_val = y_train[-1:]

        device = torch.device("cpu")
        model = self._PriceForecaster().to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-3)

        def _to_tensor(arr: np.ndarray) -> torch.Tensor:
            return torch.tensor(arr, dtype=torch.float32, device=device)

        X_train_t = _to_tensor(X_train)
        y_train_t = _to_tensor(y_train).unsqueeze(-1)
        X_val_t = _to_tensor(X_val)
        y_val_t = _to_tensor(y_val).unsqueeze(-1)

        best_val_loss = float("inf")
        best_state: dict | None = None
        start = time.perf_counter()
        max_seconds = max(3, self.max_fit_seconds)
        max_epochs = max(epochs, 3)
        train_loss = float("inf")

        for epoch in range(max_epochs):
            model.train()
            optimizer.zero_grad()
            preds = model(X_train_t)
            loss = criterion(preds, y_train_t)
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_preds = model(X_val_t)
                val_loss = criterion(val_preds, y_val_t).item()
                train_loss = loss.item()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = model.state_dict()

            if time.perf_counter() - start > max_seconds:
                print(f"[ML][TIME] Stopping training after {epoch+1} epochs due to time limit")
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        model.eval()
        key = self._category_key(category)
        self.models[key] = model.cpu()
        self.scalers[key] = scaler
        self._category_labels[key] = category
        self._save_model_and_scaler(category)

        return train_loss, best_val_loss
        
    def _forecast_prices(self, category: str, last_sequence: np.ndarray) -> np.ndarray:
        """Forecast future prices using trained model.
        
        Args:
            category: Product category
            last_sequence: Last sequence of prices (scaled)
            
        Returns:
            Array of forecasted prices (scaled)
        """
        key = self._category_key(category)
        model = self.models.get(key)
        if model is None:
            raise ValueError(f"No trained model for {category}. Call train_model_for_category first.")
        
        model.eval()
        forecasts = []
        current_seq = last_sequence.copy()
        device = torch.device("cpu")

        for _ in range(self.forecast_days):
            X = torch.tensor(
                current_seq.reshape(1, self.sequence_length, 1),
                dtype=torch.float32,
                device=device,
            )
            with torch.no_grad():
                pred = model(X).cpu().numpy()[0, 0]
            forecasts.append(pred)
            current_seq = np.append(current_seq[1:], pred)

        return np.array(forecasts)
        
    def predict_optimal_buying_window(
        self, 
        category: str,
        auto_train: bool = True
    ) -> MLBuyingWindow:
        """Predict optimal buying time using ML forecasting.
        
        Args:
            category: Product category
            auto_train: Automatically train model if not already trained
            
        Returns:
            MLBuyingWindow with ML-based recommendations
        """
        key = self._category_key(category)

        # Load data
        df = self._load_category_data(category)
        
        if df.empty:
            # Return default window if no data
            return MLBuyingWindow(
                category=category,
                forecast_horizon_days=self.forecast_days,
                predicted_prices=[],
                predicted_dates=[],
                optimal_buying_date="Unknown",
                optimal_buying_day_of_month=0,
                current_avg_price=0.0,
                predicted_min_price=0.0,
                potential_savings_pct=0.0,
                confidence_score=0.0,
                trend="unknown",
                model_trained=False
            )
        
        # Train model if needed
        if key not in self.models and auto_train:
            try:
                print(f"[ML] Training model for '{category}' (epochs={self.default_epochs})...")
                train_loss, val_loss = self.train_model_for_category(
                    category,
                    epochs=self.default_epochs,
                    validation_split=self.default_validation_split,
                )
                print(f"[ML] Trained '{category}': train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
                confidence = 1.0 - min(val_loss, 1.0)  # Convert loss to confidence
            except Exception as e:
                print(f"[ML] Could not train model for {category}: {e}")
                # If insufficient data, try to scrape once and retry
                if self.auto_scrape_on_insufficient and (isinstance(e, ValueError) and "Not enough data" in str(e)):
                    self._auto_scrape_category(category)
                    # Reload data and retry once
                    df = self._load_category_data(category)
                    try:
                        print(f"[ML] Retrying training for '{category}' after scrape...")
                        train_loss, val_loss = self.train_model_for_category(
                            category,
                            epochs=self.default_epochs,
                            validation_split=self.default_validation_split,
                        )
                        print(f"[ML] Trained '{category}' on retry: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
                        confidence = 1.0 - min(val_loss, 1.0)
                    except Exception as e2:
                        print(f"[ML] Retry training failed for {category}: {e2}")
                        return self._statistical_fallback(category, df)
                else:
                    # Fall back to statistical approach
                    # Try loading a disk-cached model before falling back
                    self._load_cached_models()
                    if key in self.models:
                        confidence = 0.8
                    else:
                        return self._statistical_fallback(category, df)
        elif key not in self.models:
            raise ValueError(f"No trained model for {category} and auto_train=False")
        else:
            # Use existing model
            confidence = 0.8  # Default confidence for cached model
        
        # Get last sequence for forecasting
        scaler = self.scalers[key]
        prices = df['price'].values.reshape(-1, 1)
        prices_scaled = scaler.transform(prices)
        last_sequence = prices_scaled[-self.sequence_length:].flatten()
        
        # Forecast future prices
        forecasts_scaled = self._forecast_prices(category, last_sequence)
        forecasts = scaler.inverse_transform(forecasts_scaled.reshape(-1, 1)).flatten()
        
        # Generate forecast dates
        last_date = df['date'].iloc[-1]
        forecast_dates = [
            (last_date + timedelta(days=i+1)).strftime("%Y-%m-%d")
            for i in range(self.forecast_days)
        ]
        
        today = datetime.now().date()
        parsed_pairs: list[tuple[date, float, str]] = []
        for date_str, price in zip(forecast_dates, forecasts):
            try:
                dt = datetime.fromisoformat(date_str).date()
            except ValueError:
                continue
            parsed_pairs.append((dt, price, date_str))

        future_pairs = [p for p in parsed_pairs if p[0] >= today]
        if not future_pairs:
            future_pairs = parsed_pairs

        if not future_pairs:
            return self._statistical_fallback(category, df)

        min_date, predicted_min, optimal_date_str = min(future_pairs, key=lambda item: item[1])
        optimal_date = optimal_date_str
        optimal_day = min_date.day

        sorted_pairs = sorted(future_pairs, key=lambda item: item[1])
        top_buy_dates = [p[2] for p in sorted_pairs[:3]]

        month_prices: defaultdict[int, list[float]] = defaultdict(list)
        for dt, price, _ in future_pairs:
            month_prices[dt.month].append(price)
        month_scores = sorted(
            (
                (month, sum(values) / len(values))
                for month, values in month_prices.items()
                if values
            ),
            key=lambda item: item[1],
        )
        if month_scores:
            best_months = [month_name[month_scores[0][0]]]
        else:
            try:
                fallback_month = datetime.fromisoformat(optimal_date).month
                best_months = [month_name[fallback_month]]
            except ValueError:
                best_months = []
        
        # Current average price
        current_avg = df['price'].iloc[-7:].mean()  # Last week average
        
        # Calculate potential savings
        savings_pct = ((current_avg - predicted_min) / current_avg) * 100
        
        # Determine trend
        if forecasts[0] > forecasts[-1]:
            trend = "decreasing"
        elif forecasts[0] < forecasts[-1]:
            trend = "increasing"
        else:
            trend = "stable"
        
        window = MLBuyingWindow(
            category=category,
            forecast_horizon_days=self.forecast_days,
            predicted_prices=forecasts.tolist(),
            predicted_dates=forecast_dates,
            optimal_buying_date=optimal_date,
            optimal_buying_day_of_month=optimal_day,
            current_avg_price=float(current_avg),
            predicted_min_price=float(predicted_min),
            potential_savings_pct=float(savings_pct),
            confidence_score=float(confidence),
            trend=trend,
            model_trained=True,
            top_buy_dates=top_buy_dates,
            best_months=best_months,
        )
        print(f"[ML] Recommendation for '{category}': {window.optimal_buying_date} (save {window.potential_savings_pct:.1f}%)")
        return window
        
    def _statistical_fallback(self, category: str, df: pd.DataFrame) -> MLBuyingWindow:
        """Fallback to statistical method if ML training fails."""
        # Simple moving average forecast
        window_size = 7
        if len(df) < window_size:
            window_size = len(df)
            
        recent_prices = df['price'].iloc[-window_size:]
        avg_price = recent_prices.mean()
        min_price = recent_prices.min()
        
        # Simple heuristic: assume pattern repeats
        last_date = df['date'].iloc[-1]
        forecast_dates = [
            (last_date + timedelta(days=i+1)).strftime("%Y-%m-%d")
            for i in range(self.forecast_days)
        ]

        # Use historical pattern
        forecasts = [avg_price] * self.forecast_days

        savings_pct = ((avg_price - min_price) / avg_price) * 100 if avg_price > 0 else 0.0
        top_buy_dates = forecast_dates[:3]
        best_months = [month_name[last_date.month]] if last_date is not None else []

        window = MLBuyingWindow(
            category=category,
            forecast_horizon_days=self.forecast_days,
            predicted_prices=forecasts,
            predicted_dates=forecast_dates,
            optimal_buying_date=forecast_dates[0],
            optimal_buying_day_of_month=int(forecast_dates[0].split('-')[2]),
            current_avg_price=float(avg_price),
            predicted_min_price=float(min_price),
            potential_savings_pct=float(savings_pct),
            confidence_score=0.3,  # Low confidence for statistical fallback
            trend="stable",
            model_trained=False,
            top_buy_dates=top_buy_dates,
            best_months=best_months,
        )
        print(f"[ML] Fallback recommendation for '{category}': {window.optimal_buying_date} (save {window.potential_savings_pct:.1f}%)")
        return window
        
    def generate_ml_buying_calendar(self, categories: Optional[list[str]] = None) -> pd.DataFrame:
        """Generate buying calendar for multiple categories using ML.
        
        Args:
            categories: List of categories to analyze. If None, analyze all.
            
        Returns:
            DataFrame with recommendations for each category
        """
        if categories is None:
            # Get all categories from database
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT DISTINCT search_term FROM listings WHERE price IS NOT NULL")
            categories = [row[0] for row in cursor.fetchall()]
            conn.close()
        
        results = []
        for cat in categories:
            try:
                window = self.predict_optimal_buying_window(cat)
                results.append({
                    'category': window.category,
                    'optimal_date': window.optimal_buying_date,
                    'day_of_month': window.optimal_buying_day_of_month,
                    'current_price': window.current_avg_price,
                    'predicted_min': window.predicted_min_price,
                    'savings_pct': window.potential_savings_pct,
                    'confidence': window.confidence_score,
                    'trend': window.trend,
                    'ml_trained': window.model_trained
                })
            except Exception as e:
                print(f"Warning: Could not analyze {cat}: {e}")
                continue
        
        return pd.DataFrame(results)
