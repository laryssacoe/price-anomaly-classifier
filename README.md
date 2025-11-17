# Price Anomaly Classifier

This repository contains an anomaly model based on the data collection for a multi-marketplace price system. 

## Prerequisites

- Python 3.13 (virtual environment should be configured at `.venv/`).
- Playwright browsers (installed via `poetry run playwright install`).

## Quick start

```bash
# install dependencies
.venv/bin/poetry install

# run parser tests
.venv/bin/poetry run pytest

# run a single company live scraper
.venv/bin/poetry run price-scrape scrape --site ebay --site etsy --search-term "wireless earbuds" --request-delay 8 --render-delay 5 --no-persist

# generate summary report artifacts
.venv/bin/poetry run price-scrape report

# compute anomaly scores for recent datasets
.venv/bin/poetry run price-scrape anomalies --top-k 15

# launch web dashboard (after precomputing buying guide)
cd webapp && python app.py
```

**Important**: The package has been renamed from `price_anomaly_classifier` to `anomalies`. If you cloned an older version, reinstall:

```bash
.venv/bin/pip install -e .
```

Results are stored under `data/`:

- `raw_listings_YYYYMMDD_HHMMSS.parquet` – canonical dataset snapshot.
- `pretty_listings_YYYYMMDD_HHMMSS.csv` – human-friendly table exported by the reporting command.
- `reports/` – markdown summaries and figures created via `price-scrape report`.
- `anomalies/` – scored datasets highlighting price outliers.
- `listings.sqlite` – append-only SQLite database for analytics.
- `debug/` – raw HTML snapshots captured when a scraper returns zero listings.

## Analytics toolkit

- `price-scrape report` produces a markdown summary, prettified CSV, and charts (price distribution, top sellers).
- `price-scrape anomalies` aggregates all `raw_listings_*.csv` files, computes robust MAD-based anomaly scores per store, writes a timestamped CSV under `data/anomalies/`, and prints the top-scoring listings in the terminal.
- `price-scrape scrape-all` walks every search term in `configs/search_terms.txt`, runs polite sequential scrapes, appends entries to `data/logs/run_history.csv`, and can optionally trigger reports/anomaly scoring once the batch finishes.
- **Web Dashboard** at `webapp/` provides interactive anomaly detection and ML-powered buying guide recommendations (see `webapp/README.md`).

## Batch scraping at scale

- Curate high-value queries in `configs/search_terms.txt` (one per line; `#` prefixes mark comments). The list now includes electronics, home goods, beauty, and outdoor essentials to diversify coverage.
- Launch the orchestrated loop via the project script:
	```bash
	SCRAPE_MAX_LISTINGS=90 \
	SCRAPE_REQUEST_DELAY=7 \
	SCRAPE_RENDER_DELAY=5 \
	SCRAPE_SLEEP_BETWEEN=20 \
	SCRAPE_POST_REPORT=1 \
	SCRAPE_POST_ANOMALIES=0 \
	./scripts/batch_scrape.sh
	```
	Environment knobs:
	- `SCRAPE_SITES` (`amazon,ebay,etsy` by default) lets you exclude marketplaces.
	- `SCRAPE_POST_REPORT` / `SCRAPE_POST_ANOMALIES` toggle downstream analytics without manual intervention.
	- `SCRAPE_POST_REPORT_OUTPUT_DIR` and `SCRAPE_POST_ANOMALIES_OUTPUT_DIR` override artifact destinations.
- Each run appends a row to `data/logs/run_history.csv` with timestamp, search term, outcome, row counts, and the exact CSV/Parquet paths that were written. This makes it simple to audit coverage and backfill failures.
- Reports run automatically after each batch (set `SCRAPE_POST_REPORT=0` to skip), while anomaly scoring remains disabled unless you opt in with `SCRAPE_POST_ANOMALIES=1`.
- Prefer the built-in CLI variant if you want a pure Python workflow:
	```bash
	.venv/bin/poetry run price-scrape scrape-all \
		--search-file configs/search_terms.txt \
		--sleep-between 12 \
		--max-listings 90 \
		--post-report \
		--no-post-anomalies
	```
	The command respects the same options as `scrape` (e.g., `--site`, delays, `--no-persist`) and writes the same artifacts expected by the shell script.
- For long-term operating guidance (scheduling, storage, backfill cadence), see `docs/six_month_collection_plan.md`.

## Configuration

Settings are defined in `src/anomalies/config.py` and can be extended or overridden via the CLI. Key toggles:

- `Settings.data_dir`: destination for persisted artifacts.
- `SiteConfig`: per-store options (`name`, `search_term`, `max_listings`, `enabled`).
- `Settings.request_delay`: randomised cooldown per request for polite crawling (CLI: `--request-delay`).
- `Settings.browser_render_delay`: extra Playwright wait time after navigation for dynamic content (CLI: `--render-delay`).
- `Settings.storefront_timeout`: navigation timeout (CLI: `--storefront-timeout`).

## Testing & linting

```bash
# unit tests
.venv/bin/poetry run pytest

# linting + formatting 
.venv/bin/poetry run ruff check src tests
.venv/bin/poetry run black --check src tests
```


## Troubleshooting

- **`zsh: command not found: poetry`** – use the bundled `.venv/bin/poetry` binary.
- **Playwright timeouts / challenges** – increase `Settings.storefront_timeout`, add a proxy, or run headful mode to complete bot checks manually.
- **Empty datasets** – the CLI exits with code 1 and points to `data/debug/*.html` for inspection. Update selectors, increase render delays, or rotate user agents/proxies as needed.

## ML buying guide cache

The dashboard only surfaces optimal buying time recommendations that have already been trained and stored on disk. Generate (or refresh) the cache with:

```bash
python scripts/precompute_buying_guide.py \
  --output data/buying_guide_cache.json \
  --max-categories 75 \
  --refresh-hours 24 \
  --sequence-length 30
```

Key behaviors:

- Training is capped to ~12 seconds per category and uses the most recent 120 days of history, keeping end-to-end runtime under an hour even for large catalogs.
- `--refresh-hours` skips categories whose cached model is newer than the threshold so repeat runs only retrain stale data.
- `--max-categories` limits the number of categories processed in one pass if you want even shorter batches.
- `--sequence-length` controls the LSTM lookback window (default 30 days for richer seasonality capture).
- Every successful training run immediately persists its recommendation; the app dropdown lists exactly those cached categories and `/api/buying-guide` simply returns the stored result.
- The ML forecaster now uses a lightweight PyTorch LSTM backend, so hitting the cache builder or `/api/train-category` completes in seconds on CPU-only laptops (no TensorFlow warm-up required).
