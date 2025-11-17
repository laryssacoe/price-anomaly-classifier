"""
Web application for Price Anomaly Classifier.

Provides a user-friendly interface for:
- Anomaly detection across multiple methods
- LSTM-based predictions
- Optimal buying time recommendations
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Optional

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from anomalies.anomaly.detector import DetectionMethod
from anomalies.anomaly.scoring import AnomalyScorer
from anomalies.timeseries.buying_guide_cache import BuyingGuideCache
from anomalies.timeseries.ml_buying_predictor import (
    MLBuyingTimePredictor,
)

app = Flask(__name__)
CORS(app)  # enable CORS for API endpoints

# Configuration
DATA_DIR = Path(__file__).parent.parent / "data"
DB_PATH = DATA_DIR / "listings.sqlite"
BUYING_GUIDE_CACHE_PATH = DATA_DIR / "buying_guide_cache.json"

# initialize a single ML predictor to cache models across requests
ML_PREDICTOR = MLBuyingTimePredictor(
    DB_PATH,
    forecast_days=30,
    sequence_length=30,
)

BUYING_GUIDE_CACHE_LOCK = threading.Lock()
BUYING_GUIDE_CACHE_WRITER = BuyingGuideCache(BUYING_GUIDE_CACHE_PATH, lock=BUYING_GUIDE_CACHE_LOCK)

# In-memory training progress tracker (legacy endpoints)
TRAINING_STATUS: dict[str, dict] = {}

# Cached buying guide metadata
_BUYING_GUIDE_CACHE: dict | None = None
_BUYING_GUIDE_CACHE_MTIME: float | None = None


def _load_buying_guide_cache() -> Optional[dict]:
    """Load the precomputed buying guide cache if present."""
    try:
        mtime = BUYING_GUIDE_CACHE_PATH.stat().st_mtime
    except FileNotFoundError:
        return None
    except OSError:
        return None

    global _BUYING_GUIDE_CACHE, _BUYING_GUIDE_CACHE_MTIME  # noqa: PLW0603

    if _BUYING_GUIDE_CACHE is None or _BUYING_GUIDE_CACHE_MTIME != mtime:
        try:
            with BUYING_GUIDE_CACHE_PATH.open("r", encoding="utf-8") as fh:
                _BUYING_GUIDE_CACHE = json.load(fh)
                _BUYING_GUIDE_CACHE_MTIME = mtime
        except Exception as exc:  # noqa: BLE001
            print(f"[BUYING_GUIDE][CACHE] Failed to load cache: {exc}")
            _BUYING_GUIDE_CACHE = None
            _BUYING_GUIDE_CACHE_MTIME = None
            return None

    return _BUYING_GUIDE_CACHE


def _invalidate_buying_guide_cache() -> None:
    """Force the next read to reload the cache from disk."""
    global _BUYING_GUIDE_CACHE, _BUYING_GUIDE_CACHE_MTIME  # noqa: PLW0603
    _BUYING_GUIDE_CACHE = None
    _BUYING_GUIDE_CACHE_MTIME = None


def _find_cached_category(category: str) -> tuple[str | None, dict | None]:
    cache = _load_buying_guide_cache()
    if not cache:
        return None, None

    categories = cache.get("categories", {})
    if category in categories:
        return category, categories[category]

    lowered = category.strip().lower()
    for key, value in categories.items():
        if key.strip().lower() == lowered:
            return key, value

    return None, None

def _get_training_entry(category: str):
    entry = TRAINING_STATUS.get(category)
    if not entry:
        entry = {
            "status": "idle",  # idle|training|ready|error
            "progress": 0,
            "message": "",
            "started_at": None,
            "updated_at": None,
        }
        TRAINING_STATUS[category] = entry
    return entry

def _start_background_training(category: str, epochs: int | None = None):
    if category in ML_PREDICTOR.models:
        ent = _get_training_entry(category)
        ent.update({"status": "ready", "progress": 100, "message": "Model already trained"})
        return False

    ent = _get_training_entry(category)
    if ent["status"] == "training":
        return False

    def run():
        ent.update({"status": "training", "progress": 0, "message": "Initializing", "started_at": time.time(), "updated_at": time.time()})
        total_epochs = epochs or ML_PREDICTOR.default_epochs

        try:
            print(f"[TRAIN][{category}] Calling train_model_for_category...")
            ent.update({"progress": 5, "message": f"Training ({total_epochs} epochs max)", "updated_at": time.time()})
            ML_PREDICTOR.train_model_for_category(
                category,
                epochs=total_epochs,
                validation_split=ML_PREDICTOR.default_validation_split,
            )
            print(f"[TRAIN][{category}] Training complete!")
            cache_msg = "Training complete"
            try:
                window = ML_PREDICTOR.predict_optimal_buying_window(category, auto_train=False)
                BUYING_GUIDE_CACHE_WRITER.upsert_recommendation(window)
                _invalidate_buying_guide_cache()
                cache_msg = "Training complete; recommendation cached"
                print(f"[TRAIN][{category}] Recommendation cached to {BUYING_GUIDE_CACHE_PATH.name}")
            except Exception as cache_exc:  # noqa: BLE001
                cache_msg = f"Training complete; caching failed: {cache_exc}"
                print(f"[TRAIN][{category}] Failed to cache recommendation: {cache_exc}")
            ent.update({"status": "ready", "progress": 100, "message": cache_msg, "updated_at": time.time()})
        except Exception as e:
            print(f"[TRAIN][{category}] Error: {e}")
            traceback.print_exc()
            ent.update({"status": "error", "message": str(e), "updated_at": time.time()})
            try:
                BUYING_GUIDE_CACHE_WRITER.record_failure(category, str(e))
                _invalidate_buying_guide_cache()
            except Exception as cache_exc:  # noqa: BLE001
                print(f"[TRAIN][{category}] Failed to record failure in cache: {cache_exc}")

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return True


@app.route("/")
def index():
    """Render main dashboard."""
    return render_template("index.html")


@app.route("/api/categories", methods=["GET"])
def get_categories():
    """Get list of all product categories."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT DISTINCT search_term FROM listings WHERE search_term IS NOT NULL ORDER BY search_term")
        categories = [row[0] for row in cursor.fetchall()]
        conn.close()
        
        return jsonify({"categories": categories, "count": len(categories)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/ml-trained-categories", methods=["GET"])
def get_ml_trained_categories():
    """Return list of categories that currently have an ML model cached/trained (includes disk cache)."""
    try:
        cache = _load_buying_guide_cache()
        categories = []
        generated_at = None
        if cache:
            categories = sorted(cache.get("categories", {}).keys())
            generated_at = cache.get("generated_at")
        response = {
            "categories": categories,
            "count": len(categories),
            "generated_at": generated_at,
            "source": "precomputed",
        }
        if not categories:
            response["message"] = (
                "No cached recommendations found. Run scripts/precompute_buying_guide.py "
                "or POST to /api/train-category to generate them."
            )
        return jsonify(response)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/train-category", methods=["POST"])
def train_category():
    try:
        data = request.get_json() or {}
        category = data.get("category")
        epochs = data.get("epochs")
        if not category:
            return jsonify({"error": "category is required"}), 400
        started = _start_background_training(category, epochs=epochs)
        ent = _get_training_entry(category)
        code = 202 if ent["status"] == "training" else 200
        return jsonify({"status": ent["status"], "progress": ent["progress"], "message": ent["message"]}), code
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/training-status", methods=["GET"])
def training_status():
    try:
        category = request.args.get("category")
        if not category:
            return jsonify({"error": "category is required"}), 400
        ent = _get_training_entry(category)
        return jsonify({"status": ent["status"], "progress": ent["progress"], "message": ent["message"]})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/trainable-categories", methods=["GET"])
def get_trainable_categories():
    """Return categories that have sufficient historical days to train (>= sequence_length+10)."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        # Count distinct days per search_term
        cursor.execute(
            """
            SELECT search_term, COUNT(DISTINCT DATE(collected_at)) as days
            FROM listings
            WHERE search_term IS NOT NULL AND price IS NOT NULL
            GROUP BY search_term
            HAVING days >= ?
            ORDER BY days DESC, search_term
            """,
            (ML_PREDICTOR.sequence_length + 10,)
        )
        rows = cursor.fetchall()
        conn.close()
        categories = [r[0] for r in rows]
        return jsonify({"categories": categories, "count": len(categories), "min_days_required": ML_PREDICTOR.sequence_length + 10})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/stores", methods=["GET"])
def get_stores():
    """Get list of all stores."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT DISTINCT store FROM listings WHERE store IS NOT NULL ORDER BY store")
        stores = [row[0] for row in cursor.fetchall()]
        conn.close()
        
        return jsonify({"stores": stores, "count": len(stores)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/stats", methods=["GET"])
def get_stats():
    """Get overall database statistics."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        # Total listings
        cursor.execute("SELECT COUNT(*) FROM listings")
        total_listings = cursor.fetchone()[0]
        
        # Date range
        cursor.execute(
            "SELECT MIN(collected_at), MAX(collected_at) FROM listings"
        )
        min_date, max_date = cursor.fetchone()
        
        # Categories count
        cursor.execute("SELECT COUNT(DISTINCT search_term) FROM listings")
        total_categories = cursor.fetchone()[0]

        # Stores count (use correct column name 'store')
        cursor.execute("SELECT COUNT(DISTINCT store) FROM listings")
        total_stores = cursor.fetchone()[0]
        
        # Average price
        cursor.execute("SELECT AVG(price) FROM listings WHERE price IS NOT NULL")
        avg_price = cursor.fetchone()[0]
        
        conn.close()
        
        return jsonify({
            "total_listings": total_listings,
            "total_categories": total_categories,
            "total_stores": total_stores,
            "avg_price": round(avg_price, 2) if avg_price else 0,
            "date_range": {
                "start": str(min_date) if min_date else None,
                "end": str(max_date) if max_date else None,
            }
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/anomalies", methods=["POST"])
def detect_anomalies():
    """Detect price anomalies using specified method.
    
    Request JSON:
        {
            "method": "zscore",  # zscore, mad, iqr, or combined
            "category": "wireless earbuds",  # optional
            "store": "Amazon",  # optional
            "threshold": 3.0  # optional, method-dependent
        }
    
    Returns:
        {
            "anomalies": [...],
            "stats": {...},
            "method": "zscore"
        }
    """
    try:
        data = request.get_json() or {}
        
        method = data.get("method", "combined")
        if isinstance(method, str) and method.lower() == "isolation_forest":
            return jsonify({
                "error": "Isolation Forest detection has been retired. Please choose combined, zscore, mad, or iqr.",
                "allowed_methods": ["combined", "zscore", "mad", "iqr"],
            }), 400
        category = data.get("category")
        store = data.get("store")
        threshold = data.get("threshold")
        
        # Create scorer with specified method
        try:
            method_enum = DetectionMethod[method.upper()]
        except KeyError:
            method_enum = DetectionMethod.COMBINED
        
        scorer = AnomalyScorer(method=method_enum)
        
        # Score anomalies
        result = scorer.score_from_sqlite(db_path=DB_PATH, top_k=100)
        results = result.scored_df
        
        # Filter by category/store if specified
        if category:
            results = results[results["search_term"] == category]
        if store:
            results = results[results["store"] == store]
        
        # Get the anomaly column name based on method
        if method_enum == DetectionMethod.COMBINED:
            anomaly_col = "combined_anomaly"
            score_col = "combined_score"
        elif method_enum == DetectionMethod.ZSCORE:
            anomaly_col = "zscore_anomaly"
            score_col = "zscore"
        elif method_enum == DetectionMethod.MAD:
            anomaly_col = "mad_anomaly"
            score_col = "mad_score"
        elif method_enum == DetectionMethod.IQR:
            anomaly_col = "iqr_anomaly"
            score_col = "iqr_score"
        else:
            anomaly_col = "combined_anomaly"
            score_col = "combined_score"
        
        # Decide which rows to return based on anomaly count:
        # - If anomalies found <= 50, return exactly that many anomalies (no trimming)
        # - If anomalies found > 50, return the top 50 by score
        anomalies_df = results
        if anomaly_col in results.columns:
            try:
                anomalies_df = results[results[anomaly_col] == True]
            except Exception:
                anomalies_df = results

        total_anomalies_found = len(anomalies_df)

        if total_anomalies_found == 0:
            top_results = anomalies_df.head(0)
        elif total_anomalies_found > 50:
            # More than 50 anomalies: return only the top 50
            if score_col in anomalies_df.columns:
                top_results = anomalies_df.nlargest(50, score_col)
            else:
                top_results = anomalies_df.head(50)
        else:
            # 50 or fewer anomalies: return all of them (optionally sorted for readability)
            if score_col in anomalies_df.columns:
                top_results = anomalies_df.sort_values(score_col, ascending=False)
            else:
                top_results = anomalies_df
        
        # Convert timestamps to strings for JSON serialization
        if 'collected_at' in top_results.columns:
            top_results = top_results.copy()
            top_results['collected_at'] = top_results['collected_at'].astype(str)
        
        anomalies = top_results.to_dict("records")
        
        # Calculate stats
        total_anomalies = total_anomalies_found
        stats = {
            "total_analyzed": len(results),
            "total_anomalies": total_anomalies,
            "anomaly_rate": round(
                total_anomalies / len(results) * 100, 2
            ) if len(results) > 0 else 0,
            "avg_anomaly_score": round(results[score_col].mean(), 3) if score_col in results.columns else 0,
        }
        
        return jsonify({
            "anomalies": anomalies,
            "stats": stats,
            "method": method,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/buying-guide", methods=["POST"])
def get_buying_guide():
    """Get ML-based optimal buying time recommendations.
    
    Request JSON:
        {
            "category": "wireless earbuds"  # optional
        }
    
    Returns:
        {
            "recommendations": [...],
            "calendar": [...]
        }
    """
    try:
        data = request.get_json() or {}
        category = data.get("category")
        
        if not category:
            return jsonify({"error": "category is required for ML buying guide"}), 400

        cache = _load_buying_guide_cache()
        if not cache or not cache.get("categories"):
            return jsonify({
                "error": "Precomputed buying guide not found. Run scripts/precompute_buying_guide.py to generate recommendations.",
            }), 503

        matched_name, recommendation = _find_cached_category(category)

        if recommendation is None:
            available = sorted(cache.get("categories", {}).keys())
            return jsonify({
                "error": f"No recommendation found for category '{category}'.",
                "available_categories": available,
            }), 404

        payload = dict(recommendation)
        payload.setdefault("category", matched_name or category)

        return jsonify({
            "recommendation": payload,
            "generated_at": cache.get("generated_at"),
            "source": "precomputed",
        })
    except Exception as e:
        # Log server-side for debugging while returning JSON error
        print(f"/api/buying-guide error: {e}")
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/price-history", methods=["POST"])
def get_price_history():
    """Get price history for a product category.
    
    Request JSON:
        {
            "category": "wireless earbuds",
            "store": "Amazon"  # optional
        }
    
    Returns:
        {
            "data": [...],
            "stats": {...}
        }
    """
    try:
        data = request.get_json() or {}
        category = data.get("category")
        store = data.get("store")
        
        if not category:
            return jsonify({"error": "category is required"}), 400
        
        # Query price history
        conn = sqlite3.connect(DB_PATH)
        
        query = """
            SELECT 
                collected_at,
                price,
                store,
                name
            FROM listings
            WHERE search_term = ?
        """
        params = [category]
        
        if store:
            query += " AND store = ?"
            params.append(store)
        
        query += " ORDER BY collected_at"
        
        cursor = conn.cursor()
        cursor.execute(query, params)
        
        rows = cursor.fetchall()
        conn.close()
        
        # Format data
        price_data = [
            {
                "date": row[0],
                "price": row[1],
                "store": row[2],
                "title": row[3],
            }
            for row in rows
        ]
        
        # Calculate stats
        prices = [row[1] for row in rows if row[1] is not None]
        stats = {
            "count": len(prices),
            "avg": round(sum(prices) / len(prices), 2) if prices else 0,
            "min": round(min(prices), 2) if prices else 0,
            "max": round(max(prices), 2) if prices else 0,
        }
        
        return jsonify({
            "data": price_data,
            "stats": stats,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
