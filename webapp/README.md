# Price Anomaly Classifier - Web Application

Interactive web dashboard for price anomaly detection and optimal buying time predictions powered by LSTM forecasting.

## Features

### 1. **Overview Dashboard**
- Real-time statistics on total listings, categories, and stores
- Average price tracking across all products
- Date range coverage

### 2. **Anomaly Detection**
- Multiple detection methods:
  - Z-Score (statistical outlier detection)
  - MAD (Median Absolute Deviation)
  - IQR (Interquartile Range)
  - Combined ensemble method
- Filter by category and store
- Real-time anomaly scoring and severity classification
- Interactive results table with top anomalies

### 3. **Optimal Buying Time Guide (ML-Powered)**
- **PyTorch LSTM forecasting** with 30-day lookback window
- **Precomputed recommendations** served from cache for instant response
- Day-of-month predictions (e.g., "Buy around day 5-7")
- Future buy dates and best months to plan ahead
- Potential savings percentage with confidence scoring
- Price trend analysis (increasing/decreasing/stable)
- Interactive buying calendar showing ML-trained categories

> **Note**: The dashboard surfaces only categories with cached LSTM models. Run `scripts/precompute_buying_guide.py` to train and cache new recommendations.

## Running the Application

### Start the Flask Server

```bash
cd webapp
python app.py
```

The server will start on `http://localhost:5001`

### Access the Dashboard

Open your web browser and navigate to:
```
http://localhost:5001
```

## Precompute Buying Guide Cache

The dashboard reads ML recommendations from `data/buying_guide_cache.json`. Generate or refresh the cache:

```bash
python scripts/precompute_buying_guide.py \
  --max-categories 75 \
  --refresh-hours 24 \
  --sequence-length 30
```

This trains LSTM models for categories with sufficient historical data (~40+ days) and caches their optimal buying windows.

## API Endpoints

### GET `/api/stats`
Get overall database statistics
- Total listings, categories, stores
- Average price and date range

### GET `/api/categories`
Get list of all product categories

### GET `/api/stores`
Get list of all marketplace stores

### POST `/api/anomalies`
Detect price anomalies

Request body:
```json
{
  "method": "combined",
  "category": "wireless earbuds",
  "store": "Amazon"
}
```

**Note**: Isolation Forest detection has been retired. Supported methods: `combined`, `zscore`, `mad`, `iqr`.

Response:
```json
{
  "anomalies": [...],
  "stats": {
    "total_analyzed": 1000,
    "total_anomalies": 35,
    "anomaly_rate": 3.5,
    "avg_anomaly_score": 0.652
  },
  "method": "combined"
}
```

### POST `/api/buying-guide`
Get ML-based optimal buying time recommendations (cached)

Request body:
```json
{
  "category": "wireless earbuds"
}
```

Response:
```json
{
  "recommendation": {
    "category": "wireless earbuds",
    "best_time": "Day 5-7 of the month",
    "best_day_of_month": 5,
    "current_price": 173.07,
    "predicted_min_price": 57.43,
    "potential_savings_pct": 66.8,
    "confidence": 95,
    "trend": "stable",
    "ml_trained": true,
    "top_buy_dates": ["2025-12-05", "2025-12-15", "2025-12-22"],
    "best_months": ["November", "May", "June"]
  },
  "generated_at": "2025-11-17T10:30:00Z",
  "source": "precomputed"
}
```

> Returns cached LSTM predictions. Categories without a trained model will return a 404 error prompting you to run the precompute script.

### POST `/api/price-history`
Get price history for a product category

Request body:
```json
{
  "category": "wireless earbuds",
  "store": "Amazon"
}
```

Response:
```json
{
  "data": [
    {
      "date": "2025-05-10T12:00:00",
      "price": 89.99,
      "store": "Amazon",
      "title": "Wireless Earbuds..."
    },
    ...
  ],
  "stats": {
    "count": 1500,
    "avg": 173.07,
    "min": 49.99,
    "max": 299.99
  }
}
```

## Technology Stack

### Backend
- **Flask** - Python web framework
- **Flask-CORS** - Cross-origin resource sharing
- **SQLite** - Database for price listings
- **PyTorch** - LSTM neural network forecasting
- **pandas** - Data manipulation
- **NumPy** - Numerical computations
- **scikit-learn** - Preprocessing (MinMaxScaler)

### Frontend
- **Bootstrap 5** - UI framework
- **Bootstrap Icons** - Icon library
- **Vanilla JavaScript** - Client-side logic
- **Fetch API** - HTTP requests

## Key Features

### ML-Powered Buying Predictions
- **LSTM forecasting** with 30-day historical window
- **Offline precomputation** keeps API response times under 100ms
- **Cached models** survive server restarts
- Confidence scoring based on validation loss and data density

### Real-Time Anomaly Detection
All anomaly analysis runs in real-time on your data:
- No pre-computed results
- Always up-to-date with latest listings
- Dynamic filtering and customization

### Statistical Rigor
- Multiple anomaly detection methods with ensemble voting
- Confidence scoring based on validation metrics
- Robust MAD and IQR outlier detection

## Removed Features

### Granger Causality Analysis
The Granger causality feature has been removed from the UI due to insufficient cross-platform data density. The underlying analysis code (`anomalies.timeseries.causality`) remains in the codebase and can be invoked programmatically if you have denser time-series coverage across multiple marketplaces.

## Development

### Project Structure
```
webapp/
├── app.py                 # Flask application and API routes
├── templates/
│   └── index.html        # Main dashboard UI
└── README.md             # This file
```

### Adding New Features

1. **Add API endpoint** in `app.py`
2. **Add UI section** in `templates/index.html`
3. **Add JavaScript handler** for API calls

### Customization

**Change port:**
```python
app.run(debug=True, host="0.0.0.0", port=8080)
```

## Troubleshooting

### CORS Errors
If you see CORS errors in the browser console, ensure Flask-CORS is installed:
```bash
pip install flask-cors
```

### Database Not Found
Ensure the database path is correct in `app.py`:
```python
DB_PATH = DATA_DIR / "listings.sqlite"
```

### No Buying Guide Data
If the buying guide dropdown is empty:
1. Run `python scripts/precompute_buying_guide.py` to train models
2. Ensure `data/buying_guide_cache.json` exists
3. Check that categories have sufficient historical data (30+ days minimum)

### No Data Displayed
1. Check that you have data in the database
2. Verify API endpoints are responding (check browser console)
3. Ensure the Flask server is running
