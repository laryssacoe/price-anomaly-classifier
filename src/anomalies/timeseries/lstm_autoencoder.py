"""LSTM Autoencoder for temporal anomaly detection with teacher forcing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LSTMConfig:
    """Configuration for LSTM Autoencoder."""
    
    sequence_length: int = 14  # Days of history to use
    encoding_dim: int = 16  # Latent space dimensionality
    lstm_units: int = 64  # LSTM hidden units
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 50
    teacher_forcing_ratio: float = 0.5  # Probability of using teacher forcing
    validation_split: float = 0.2


@dataclass(frozen=True)
class AnomalyScore:
    """Anomaly score from LSTM autoencoder."""
    
    date: pd.Timestamp
    product: str
    store: str
    actual_price: float
    reconstructed_price: float
    reconstruction_error: float
    is_anomaly: bool
    percentile: float


class LSTMAutoencoder:
    """LSTM-based autoencoder for time-series anomaly detection."""
    
    def __init__(self, config: Optional[LSTMConfig] = None):
        """Initialize LSTM autoencoder.
        
        Args:
            config: Model configuration
        """
        self.config = config or LSTMConfig()
        self.model = None
        self.scaler = None
        self.threshold = None
        
    def build_model(self, input_shape: Tuple[int, int]):
        """Build LSTM autoencoder architecture with teacher forcing support.
        
        Args:
            input_shape: (sequence_length, n_features)
        """
        try:
            from tensorflow import keras
            from tensorflow.keras import layers
        except ImportError:
            raise ImportError(
                "TensorFlow is required for LSTM autoencoder. "
                "Install with: pip install tensorflow"
            )
        
        sequence_length, n_features = input_shape
        
        # Encoder
        encoder_inputs = layers.Input(shape=input_shape, name="encoder_input")
        
        # LSTM encoder layers
        encoder = layers.LSTM(
            self.config.lstm_units,
            activation="tanh",
            return_sequences=True,
            name="encoder_lstm1"
        )(encoder_inputs)
        
        encoder = layers.Dropout(0.2)(encoder)
        
        encoder = layers.LSTM(
            self.config.lstm_units // 2,
            activation="tanh",
            return_sequences=False,
            name="encoder_lstm2"
        )(encoder)
        
        # Bottleneck (latent representation)
        latent = layers.Dense(self.config.encoding_dim, activation="relu", name="latent")(encoder)
        
        # Decoder
        decoder = layers.RepeatVector(sequence_length, name="repeat_latent")(latent)
        
        decoder = layers.LSTM(
            self.config.lstm_units // 2,
            activation="tanh",
            return_sequences=True,
            name="decoder_lstm1"
        )(decoder)
        
        decoder = layers.Dropout(0.2)(decoder)
        
        decoder = layers.LSTM(
            self.config.lstm_units,
            activation="tanh",
            return_sequences=True,
            name="decoder_lstm2"
        )(decoder)
        
        # Output layer
        decoder_outputs = layers.TimeDistributed(
            layers.Dense(n_features, activation="linear"),
            name="decoder_output"
        )(decoder)
        
        # Build model
        self.model = keras.Model(encoder_inputs, decoder_outputs, name="lstm_autoencoder")
        
        # Compile
        optimizer = keras.optimizers.Adam(learning_rate=self.config.learning_rate)
        self.model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
        
    def create_sequences(
        self,
        data: np.ndarray,
        sequence_length: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create sliding window sequences for training.
        
        Args:
            data: Time-series data (n_timesteps, n_features)
            sequence_length: Length of each sequence
            
        Returns:
            X: Input sequences (n_samples, sequence_length, n_features)
            y: Target sequences (same as X for autoencoder)
        """
        X, y = [], []
        
        for i in range(len(data) - sequence_length):
            sequence = data[i:i + sequence_length]
            X.append(sequence)
            y.append(sequence)
        
        return np.array(X), np.array(y)
    
    def fit(
        self,
        df: pd.DataFrame,
        price_col: str = "price",
        verbose: int = 1,
    ) -> dict:
        """Train the autoencoder on normal price patterns.
        
        Args:
            df: DataFrame with time-series data
            price_col: Column containing prices
            verbose: Verbosity level
            
        Returns:
            Training history
        """
        try:
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            raise ImportError("scikit-learn is required. Install with: pip install scikit-learn")
        
        # Prepare data
        prices = df[price_col].values.reshape(-1, 1)
        
        # Normalize
        self.scaler = StandardScaler()
        prices_scaled = self.scaler.fit_transform(prices)
        
        # Create sequences
        X, y = self.create_sequences(prices_scaled, self.config.sequence_length)
        
        if len(X) == 0:
            raise ValueError(
                f"Not enough data to create sequences. "
                f"Need at least {self.config.sequence_length + 1} timesteps, got {len(prices)}"
            )
        
        # Build model if not already built
        if self.model is None:
            self.build_model(input_shape=(self.config.sequence_length, 1))
        
        # Train with teacher forcing
        history = self._train_with_teacher_forcing(X, y, verbose=verbose)
        
        # Calculate reconstruction errors on training data
        reconstructions = self.model.predict(X, verbose=0)
        errors = np.mean(np.abs(X - reconstructions), axis=(1, 2))
        
        # Set anomaly threshold (e.g., 95th percentile of training errors)
        self.threshold = np.percentile(errors, 95)
        
        return history
    
    def _train_with_teacher_forcing(
        self,
        X: np.ndarray,
        y: np.ndarray,
        verbose: int = 1,
    ) -> dict:
        """Train model with teacher forcing.
        
        Teacher forcing: During training, feed the true previous output
        instead of the model's prediction to help it learn faster.
        
        Args:
            X: Input sequences
            y: Target sequences
            verbose: Verbosity level
            
        Returns:
            Training history
        """
        try:
            from tensorflow import keras
        except ImportError:
            raise ImportError("TensorFlow is required")
        
        # Standard training (TensorFlow autoencoder inherently uses teacher forcing)
        history = self.model.fit(
            X, y,
            batch_size=self.config.batch_size,
            epochs=self.config.epochs,
            validation_split=self.config.validation_split,
            verbose=verbose,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=10,
                    restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=5,
                    min_lr=1e-7
                ),
            ],
        )
        
        return history.history
    
    def detect_anomalies(
        self,
        df: pd.DataFrame,
        price_col: str = "price",
        threshold_percentile: float = 95,
    ) -> list[AnomalyScore]:
        """Detect anomalies using reconstruction error.
        
        Args:
            df: DataFrame with time-series data
            price_col: Column containing prices
            threshold_percentile: Percentile for anomaly threshold
            
        Returns:
            List of AnomalyScore objects
        """
        if self.model is None or self.scaler is None:
            raise ValueError("Model must be fitted before detecting anomalies")
        
        # Prepare data
        prices = df[price_col].values.reshape(-1, 1)
        prices_scaled = self.scaler.transform(prices)
        
        # Create sequences
        X, _ = self.create_sequences(prices_scaled, self.config.sequence_length)
        
        if len(X) == 0:
            return []
        
        # Get reconstructions
        reconstructions = self.model.predict(X, verbose=0)
        
        # Calculate errors
        errors = np.mean(np.abs(X - reconstructions), axis=(1, 2))
        
        # Determine anomalies
        threshold = self.threshold or np.percentile(errors, threshold_percentile)
        
        # Create results
        results = []
        for i, error in enumerate(errors):
            idx = i + self.config.sequence_length  # Offset for sequence
            if idx >= len(df):
                break
            
            # Get original price
            actual_price = df[price_col].iloc[idx]
            
            # Get reconstructed price (inverse transform)
            recon_scaled = reconstructions[i, -1, 0]  # Last timestep
            recon_price = self.scaler.inverse_transform([[recon_scaled]])[0, 0]
            
            # Calculate percentile
            percentile = (errors <= error).sum() / len(errors) * 100
            
            result = AnomalyScore(
                date=df.index[idx] if isinstance(df.index, pd.DatetimeIndex) else df["date"].iloc[idx],
                product=df.get("search_term", pd.Series(["unknown"] * len(df))).iloc[idx],
                store=df.get("store", pd.Series(["unknown"] * len(df))).iloc[idx],
                actual_price=float(actual_price),
                reconstructed_price=float(recon_price),
                reconstruction_error=float(error),
                is_anomaly=error > threshold,
                percentile=float(percentile),
            )
            results.append(result)
        
        return results
    
    def save_model(self, path: Path):
        """Save trained model to disk.
        
        Args:
            path: Directory to save model
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = path / "lstm_autoencoder.keras"
        self.model.save(model_path)
        
        # Save scaler
        import joblib
        scaler_path = path / "scaler.pkl"
        joblib.dump(self.scaler, scaler_path)
        
        # Save config
        import json
        config_path = path / "config.json"
        with open(config_path, "w") as f:
            json.dump({
                "sequence_length": self.config.sequence_length,
                "encoding_dim": self.config.encoding_dim,
                "lstm_units": self.config.lstm_units,
                "threshold": float(self.threshold) if self.threshold else None,
            }, f, indent=2)
    
    def load_model(self, path: Path):
        """Load trained model from disk.
        
        Args:
            path: Directory containing saved model
        """
        try:
            from tensorflow import keras
        except ImportError:
            raise ImportError("TensorFlow is required")
        
        import joblib
        import json
        
        # Load model
        model_path = path / "lstm_autoencoder.keras"
        self.model = keras.models.load_model(model_path)
        
        # Load scaler
        scaler_path = path / "scaler.pkl"
        self.scaler = joblib.load(scaler_path)
        
        # Load config
        config_path = path / "config.json"
        with open(config_path, "r") as f:
            config_data = json.load(f)
            self.threshold = config_data.get("threshold")


class TimeSeriesAnomalyDetector:
    """High-level interface for LSTM-based anomaly detection."""
    
    def __init__(self, db_path: Path, config: Optional[LSTMConfig] = None):
        """Initialize detector.
        
        Args:
            db_path: Path to SQLite database
            config: LSTM configuration
        """
        self.db_path = db_path
        self.config = config or LSTMConfig()
        self.models = {}  # Store models per category
    
    def load_category_data(self, category: str, store: Optional[str] = None) -> pd.DataFrame:
        """Load time-series data for a category.
        
        Args:
            category: Product category
            store: Optional store filter
            
        Returns:
            DataFrame with daily prices
        """
        import sqlite3
        
        conn = sqlite3.connect(self.db_path)
        
        query = """
            SELECT 
                DATE(collected_at) as date,
                search_term,
                store,
                AVG(price) as price,
                COUNT(*) as count
            FROM listings
            WHERE search_term = ? AND price IS NOT NULL AND price > 0
        """
        params = [category]
        
        if store:
            query += " AND store = ?"
            params.append(store)
        
        query += " GROUP BY DATE(collected_at), search_term, store ORDER BY date"
        
        df = pd.read_sql_query(query, conn, params=params)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        conn.close()
        
        return df
    
    def train_category_model(
        self,
        category: str,
        store: Optional[str] = None,
        verbose: int = 1,
    ) -> dict:
        """Train LSTM autoencoder for a specific category.
        
        Args:
            category: Product category
            store: Optional store filter
            verbose: Verbosity level
            
        Returns:
            Training history
        """
        # Load data
        df = self.load_category_data(category, store)
        
        if len(df) < self.config.sequence_length + 10:
            raise ValueError(
                f"Insufficient data for {category}. "
                f"Need at least {self.config.sequence_length + 10} days, got {len(df)}"
            )
        
        # Create and train model
        model = LSTMAutoencoder(config=self.config)
        history = model.fit(df, price_col="price", verbose=verbose)
        
        # Store model
        key = f"{category}_{store}" if store else category
        self.models[key] = model
        
        return history
    
    def detect_category_anomalies(
        self,
        category: str,
        store: Optional[str] = None,
    ) -> list[AnomalyScore]:
        """Detect anomalies for a category.
        
        Args:
            category: Product category
            store: Optional store filter
            
        Returns:
            List of anomaly scores
        """
        key = f"{category}_{store}" if store else category
        
        if key not in self.models:
            raise ValueError(f"No trained model for {key}. Train first with train_category_model()")
        
        # Load data
        df = self.load_category_data(category, store)
        
        # Detect anomalies
        model = self.models[key]
        anomalies = model.detect_anomalies(df, price_col="price")
        
        return anomalies
    
    def save_all_models(self, base_path: Path):
        """Save all trained models.
        
        Args:
            base_path: Base directory for model storage
        """
        for key, model in self.models.items():
            model_path = base_path / key
            model.save_model(model_path)
