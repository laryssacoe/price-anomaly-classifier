from __future__ import annotations

import csv
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import typer

from .analysis.anomaly import score_anomalies
from .analysis.report import generate_report
from .backfill.ingest import IngestOptions, ingest_backfill_file
from .config import Settings, SiteConfig, load_settings
from .logging_config import configure_logging
from .pipeline import run_scrape

app = typer.Typer(help="Scrape marketplace listings and persist normalized datasets.")


def _prepare_settings(
    *,
    search_term: Optional[str],
    max_listings: int,
    site: Optional[list[str]],
    request_delay: Optional[float],
    render_delay: Optional[float],
    storefront_timeout: Optional[float],
) -> Settings:
    settings = load_settings()
    site_filter = {s.lower() for s in site} if site else None
    store_configs: list[SiteConfig] = []
    for cfg in settings.store_configs:
        if site_filter and cfg.name not in site_filter:
            continue
        payload = cfg.model_dump()
        payload["max_listings"] = max_listings
        if search_term:
            payload["search_term"] = search_term
        store_configs.append(SiteConfig(**payload))
    if not store_configs:
        raise typer.BadParameter("No stores selected to scrape.")
    return Settings(
        data_dir=settings.data_dir,
        store_configs=store_configs,
        storefront_timeout=storefront_timeout
        if storefront_timeout is not None
        else settings.storefront_timeout,
        request_delay=request_delay if request_delay is not None else settings.request_delay,
        browser_render_delay=render_delay
        if render_delay is not None
        else settings.browser_render_delay,
        user_agent=settings.user_agent,
    )

def _summarize_artifacts(artifacts) -> tuple[str, bool]:
    if artifacts.dataframe.empty:
        if artifacts.csv_path:
            message = (
                "No listings were collected; this can happen if the marketplace blocks automated "
                "requests or the search returned no results. Saved an empty CSV to "
                f"{artifacts.csv_path}. Check debug snapshots under data/debug and consider lowering "
                "request frequency or using a proxy."
            )
        else:
            message = (
                "No listings were collected; this can happen if the marketplace blocks automated "
                "requests or the search returned no results. Check the debug snapshots under the "
                "data/debug directory and consider lowering request frequency or using a proxy."
            )
        return message, True
    message = (
        f"Collected {len(artifacts.dataframe)} listings. "
        f"Parquet: {artifacts.parquet_path or 'skipped'}, "
        f"CSV: {artifacts.csv_path or 'skipped'}, "
        f"SQLite: {artifacts.sqlite_path or 'skipped'}"
    )
    return message, False

def _load_search_terms(search_file: Path) -> list[str]:
    if not search_file.exists():
        raise typer.BadParameter(f"Search term list not found at {search_file}")

    terms: list[str] = []
    with search_file.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            term = raw_line.strip()
            if not term or term.startswith("#"):
                continue
            terms.append(term)

    if not terms:
        raise typer.BadParameter(f"No usable search terms found in {search_file}")

    return terms

def _append_run_history(
    *,
    data_dir: Path,
    timestamp: datetime,
    search_term: str,
    status: str,
    row_count: int,
    csv_path: str,
    parquet_path: str,
    sites: Iterable[str],
    max_listings: int,
    request_delay: float | None,
    render_delay: float | None,
) -> None:
    log_dir = data_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    history_path = log_dir / "run_history.csv"

    header = [
        "timestamp_utc",
        "search_term",
        "status",
        "row_count",
        "csv_path",
        "parquet_path",
        "sites",
        "max_listings",
        "request_delay",
        "render_delay",
    ]

    file_exists = history_path.exists()
    with history_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if not file_exists:
            writer.writerow(header)
        writer.writerow(
            [
                timestamp.isoformat().replace("+00:00", "Z"),
                search_term,
                status,
                row_count,
                csv_path,
                parquet_path,
                ",".join(sorted(set(map(str, sites))))
                if sites
                else "all",
                max_listings,
                request_delay if request_delay is not None else "",
                render_delay if render_delay is not None else "",
            ]
        )

@app.command()
def scrape(
    search_term: Optional[str] = typer.Option(
        None,
        "--search-term",
        "-q",
        help="Search phrase applied across all stores.",
    ),
    max_listings: int = typer.Option(
        40,
        "--max-listings",
        "-n",
        min=1,
        max=400,
        help="Maximum listings to collect per store.",
    ),
    site: Optional[list[str]] = typer.Option(
        None,
        "--site",
        "-s",
        help="Restrict scraping to one or more store names (amazon, ebay, etsy).",
    ),
    persist: bool = typer.Option(
        True,
        "--persist/--no-persist",
        help="Whether to write output datasets to disk.",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    ),
    request_delay: Optional[float] = typer.Option(
        None,
        "--request-delay",
        min=0.0,
        help="Override delay between requests (seconds) to slow down scraping when marketplaces are sensitive.",
    ),
    render_delay: Optional[float] = typer.Option(
        None,
        "--render-delay",
        min=0.0,
        help="Extra wait time (seconds) after dynamic pages load before parsing (Playwright-based scrapers).",
    ),
    storefront_timeout: Optional[float] = typer.Option(
        None,
        "--storefront-timeout",
        min=5.0,
        help="Override navigation timeout (seconds) for storefront page loads.",
    ),
) -> None:
    """
    Run the multi-store scraping workflow.
    """

    configure_logging(getattr(logging, log_level.upper(), logging.INFO))

    settings = _prepare_settings(
        search_term=search_term,
        max_listings=max_listings,
        site=site,
        request_delay=request_delay,
        render_delay=render_delay,
        storefront_timeout=storefront_timeout,
    )

    artifacts = run_scrape(settings=settings, persist=persist, raise_on_empty=False)
    message, empty = _summarize_artifacts(artifacts)
    typer.echo(message)
    if empty:
        raise typer.Exit(code=1)

@app.command("scrape-batch")
def scrape_batch(
    runs: int = typer.Option(
        5,
        "--runs",
        min=1,
        help="Number of consecutive scrapes to execute.",
    ),
    interval: float = typer.Option(
        1800.0,
        "--interval",
        min=0.0,
        help="Delay in seconds between runs.",
    ),
    search_term: Optional[str] = typer.Option(
        None,
        "--search-term",
        "-q",
        help="Search phrase applied across all stores.",
    ),
    max_listings: int = typer.Option(
        100,
        "--max-listings",
        "-n",
        min=1,
        max=400,
        help="Maximum listings to collect per store per run.",
    ),
    site: Optional[list[str]] = typer.Option(
        None,
        "--site",
        "-s",
        help="Restrict scraping to one or more store names (amazon, ebay, etsy).",
    ),
    persist: bool = typer.Option(
        True,
        "--persist/--no-persist",
        help="Whether to write output datasets to disk for each run.",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    ),
    request_delay: Optional[float] = typer.Option(
        None,
        "--request-delay",
        min=0.0,
        help="Override delay between requests (seconds) to slow down scraping when marketplaces are sensitive.",
    ),
    render_delay: Optional[float] = typer.Option(
        None,
        "--render-delay",
        min=0.0,
        help="Extra wait time (seconds) after dynamic pages load before parsing (Playwright-based scrapers).",
    ),
    storefront_timeout: Optional[float] = typer.Option(
        None,
        "--storefront-timeout",
        min=5.0,
        help="Override navigation timeout (seconds) for storefront page loads.",
    ),
) -> None:
    """Run repeated scrapes to build a longitudinal dataset."""

    configure_logging(getattr(logging, log_level.upper(), logging.INFO))

    settings = _prepare_settings(
        search_term=search_term,
        max_listings=max_listings,
        site=site,
        request_delay=request_delay,
        render_delay=render_delay,
        storefront_timeout=storefront_timeout,
    )

    successful_runs = 0
    for run_index in range(runs):
        if run_index > 0 and interval > 0:
            time.sleep(interval)
        artifacts = run_scrape(settings=settings, persist=persist, raise_on_empty=False)
        message, empty = _summarize_artifacts(artifacts)
        typer.echo(f"[Run {run_index + 1}/{runs}] {message}")
        if not empty:
            successful_runs += 1

    if successful_runs == 0:
        raise typer.Exit(code=1)

@app.command("scrape-all")
def scrape_all(
    search_file: Path = typer.Option(
        Path("configs/search_terms.txt"),
        "--search-file",
        "-f",
        exists=True,
        file_okay=True,
        dir_okay=False,
        resolve_path=True,
        help="Path to newline-delimited search terms file (blank lines and #-prefixed comments ignored).",
    ),
    sleep_between: float = typer.Option(
        10.0,
        "--sleep-between",
        min=0.0,
        help="Pause in seconds between search terms to stay polite with marketplaces.",
    ),
    max_listings: int = typer.Option(
        80,
        "--max-listings",
        "-n",
        min=1,
        max=400,
        help="Maximum listings to collect per store for each search term.",
    ),
    site: Optional[list[str]] = typer.Option(
        None,
        "--site",
        "-s",
        help="Restrict scraping to one or more store names (amazon, ebay, etsy).",
    ),
    persist: bool = typer.Option(
        True,
        "--persist/--no-persist",
        help="Whether to write output datasets to disk for each run.",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    ),
    request_delay: Optional[float] = typer.Option(
        None,
        "--request-delay",
        min=0.0,
        help="Override delay between requests (seconds) to slow down scraping when marketplaces are sensitive.",
    ),
    render_delay: Optional[float] = typer.Option(
        None,
        "--render-delay",
        min=0.0,
        help="Extra wait time (seconds) after dynamic pages load before parsing (Playwright-based scrapers).",
    ),
    storefront_timeout: Optional[float] = typer.Option(
        None,
        "--storefront-timeout",
        min=5.0,
        help="Override navigation timeout (seconds) for storefront page loads.",
    ),
    post_report: bool = typer.Option(
        True,
        "--post-report/--no-post-report",
        help="Generate a summary report after the final scrape completes.",
    ),
    post_report_output_dir: Optional[Path] = typer.Option(
        None,
        "--post-report-output-dir",
        help="Directory to write summary markdown and figures when post-report is enabled.",
    ),
    post_anomalies: bool = typer.Option(
        False,
        "--post-anomalies/--no-post-anomalies",
        help="Score anomalies after all scrapes complete.",
    ),
    post_anomalies_output_dir: Optional[Path] = typer.Option(
        None,
        "--post-anomalies-output-dir",
        help="Directory where anomaly score CSVs will be written when post-anomalies is enabled.",
    ),
    post_anomalies_top_k: int = typer.Option(
        15,
        "--post-anomalies-top-k",
        min=1,
        max=100,
        help="Number of top anomalies to display at the end when post-anomalies is enabled.",
    ),
) -> None:
    """Iterate over every search term in the provided file and run scrapes sequentially."""

    configure_logging(getattr(logging, log_level.upper(), logging.INFO))

    terms = _load_search_terms(search_file)
    typer.echo(f"Loaded {len(terms)} search terms from {search_file}")

    overall_success = 0
    data_root: Optional[Path] = None
    for index, term in enumerate(terms, start=1):
        settings = _prepare_settings(
            search_term=term,
            max_listings=max_listings,
            site=site,
            request_delay=request_delay,
            render_delay=render_delay,
            storefront_timeout=storefront_timeout,
        )
        data_root = settings.data_dir

        typer.echo(f"[{index}/{len(terms)}] scraping: {term}")
        artifacts = run_scrape(settings=settings, persist=persist, raise_on_empty=False)

        message, empty = _summarize_artifacts(artifacts)
        typer.echo("    " + message)

        _append_run_history(
            data_dir=settings.data_dir,
            timestamp=datetime.now(timezone.utc),
            search_term=term,
            status="success" if not empty else "empty",
            row_count=len(artifacts.dataframe),
            csv_path=str(artifacts.csv_path or ""),
            parquet_path=str(artifacts.parquet_path or ""),
            sites=site or [cfg.name for cfg in settings.store_configs],
            max_listings=max_listings,
            request_delay=request_delay,
            render_delay=render_delay,
        )

        if not empty:
            overall_success += 1

        if index < len(terms) and sleep_between > 0:
            time.sleep(sleep_between)

    if overall_success == 0:
        raise typer.Exit(code=1)

    if post_report and data_root is not None:
        typer.echo("Generating summary report for latest dataset...")
        generate_report(
            csv_path=None,
            output_dir=post_report_output_dir,
            data_dir=data_root,
        )

    if post_anomalies and data_root is not None:
        typer.echo("Scoring anomalies across collected datasets...")
        score_anomalies(
            data_dir=data_root,
            output_dir=post_anomalies_output_dir,
            top_k_summary=post_anomalies_top_k,
        )


@app.command("ingest-backfill")
def ingest_backfill(
    input_path: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        writable=False,
        readable=True,
        resolve_path=True,
        help="Historical dataset to ingest (CSV or Parquet).",
    ),
    file_format: Optional[str] = typer.Option(
        None,
        "--format",
        "-F",
        help="Explicit file format (csv or parquet). Inferred from extension when omitted.",
    ),
    default_store: Optional[str] = typer.Option(
        None,
        "--store",
        help="Default store/marketplace name when the dataset lacks a store column.",
    ),
    default_currency: Optional[str] = typer.Option(
        None,
        "--currency",
        help="Default ISO currency code when the dataset lacks a currency column.",
    ),
    default_search_term: Optional[str] = typer.Option(
        None,
        "--search-term",
        help="Search term to apply when the dataset does not include one.",
    ),
    default_collected_at: Optional[str] = typer.Option(
        None,
        "--collected-at",
        help="Fallback ISO timestamp when the dataset lacks a collected_at column.",
    ),
    data_dir: Optional[Path] = typer.Option(
        None,
        "--data-dir",
        help="Override the configured data directory for ingest output.",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    ),
) -> None:
    """
    Load a historical dataset and persist it using the canonical storage layout.
    """

    configure_logging(getattr(logging, log_level.upper(), logging.INFO))

    options = IngestOptions(
        input_path=input_path,
        file_format=file_format.lower() if file_format else None,
        default_store=default_store,
        default_currency=default_currency,
        default_search_term=default_search_term,
        default_collected_at=default_collected_at,
        data_dir_override=data_dir,
    )

    artifacts = ingest_backfill_file(options)
    typer.echo(
        "Ingested historical dataset:\n"
        f"- Rows persisted: {len(artifacts.dataframe)}\n"
        f"- CSV: {artifacts.csv_path}\n"
        f"- Parquet: {artifacts.parquet_path}\n"
        f"- SQLite: {artifacts.sqlite_path}"
    )

@app.command()
def report(
    csv_path: Optional[Path] = typer.Option(
        None,
        "--csv-path",
        exists=True,
        file_okay=True,
        dir_okay=False,
        help="Optional explicit path to a raw listings CSV. Defaults to the latest in the data directory.",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        help="Directory to write summary markdown and figures. Defaults to data/reports.",
    ),
    data_dir: Optional[Path] = typer.Option(
        None,
        "--data-dir",
        help="Base data directory containing raw_listings_*.csv files. Defaults to configured data dir.",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    ),
) -> None:
    """Generate summary markdown, plots, and a prettified CSV for the latest dataset."""

    configure_logging(getattr(logging, log_level.upper(), logging.INFO))

    artifacts = generate_report(
        csv_path=csv_path,
        output_dir=output_dir,
        data_dir=data_dir,
    )

    typer.echo("Report generated:")
    typer.echo(f"- Summary: {artifacts.summary_markdown}")
    typer.echo(f"- Prettified CSV: {artifacts.pretty_csv}")
    for figure in artifacts.figures:
        typer.echo(f"- Figure: {figure}")


@app.command()
def anomalies(
    data_dir: Optional[Path] = typer.Option(
        None,
        "--data-dir",
        help="Directory containing raw_listings_*.csv files or SQLite database. Defaults to configured data dir.",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        help="Directory where anomaly reports and visualizations will be written. Defaults to data/anomalies.",
    ),
    top_k: int = typer.Option(
        20,
        "--top-k",
        min=1,
        max=100,
        help="Number of top anomalies to display and save separately.",
    ),
    method: str = typer.Option(
        "combined",
        "--method",
        "-m",
        help="Detection method: zscore, mad, iqr, isolation_forest, or combined (ensemble).",
    ),
    use_sqlite: bool = typer.Option(
        True,
        "--sqlite/--csv",
        help="Use SQLite database (True) or CSV files (False) as data source.",
    ),
    group_by: Optional[list[str]] = typer.Option(
        None,
        "--group-by",
        help="Group anomalies by columns (e.g., search_term, store) for category-specific detection.",
    ),
    zscore_threshold: float = typer.Option(
        3.0,
        "--zscore-threshold",
        min=1.0,
        help="Z-score threshold for anomaly detection.",
    ),
    mad_threshold: float = typer.Option(
        3.5,
        "--mad-threshold",
        min=1.0,
        help="MAD (Median Absolute Deviation) threshold for anomaly detection.",
    ),
    generate_visualizations: bool = typer.Option(
        True,
        "--visualizations/--no-visualizations",
        help="Generate visualization plots for anomaly reports.",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    ),
) -> None:
    """Compute anomaly scores across listings using statistical methods."""

    configure_logging(getattr(logging, log_level.upper(), logging.INFO))

    # Import the new anomaly modules
    from .anomaly.detector import AnomalyDetectionConfig, DetectionMethod
    from .anomaly.scoring import AnomalyScorer
    from .anomaly.reporting import AnomalyReporter

    # Resolve data directory
    settings = load_settings()
    data_path = data_dir or settings.data_dir
    output_path = output_dir or (data_path / "anomalies")

    # Parse detection method
    try:
        detection_method = DetectionMethod(method.lower())
    except ValueError:
        typer.echo(f"Invalid detection method: {method}. Choose from: zscore, mad, iqr, isolation_forest, combined")
        raise typer.Exit(code=1)

    # Configure detection
    config = AnomalyDetectionConfig(
        zscore_threshold=zscore_threshold,
        mad_threshold=mad_threshold,
        group_by=group_by,
    )

    # Create scorer
    scorer = AnomalyScorer(method=detection_method, config=config)

    # Score anomalies
    typer.echo(f"Running anomaly detection using method: {method}")
    typer.echo(f"Data source: {'SQLite database' if use_sqlite else 'CSV files'}")
    
    try:
        result = scorer.score_and_save(
            data_dir=data_path,
            output_dir=output_path,
            top_k=top_k,
            use_sqlite=use_sqlite,
        )
    except FileNotFoundError as e:
        typer.echo(f"Error: {e}")
        raise typer.Exit(code=1)

    # Generate report
    reporter = AnomalyReporter(result)
    reporter.print_summary()

    # Generate full report with visualizations
    if generate_visualizations:
        typer.echo(f"\nGenerating comprehensive report...")
        artifacts = reporter.generate_report(
            output_dir=output_path,
            include_visualizations=True,
        )
        
        typer.echo(f"\nReport files generated:")
        typer.echo(f"  Summary (JSON): {artifacts.summary_json}")
        typer.echo(f"  Summary (TXT):  {artifacts.summary_txt}")
        typer.echo(f"  Top Anomalies:  {artifacts.top_anomalies_csv}")
        
        if artifacts.visualizations:
            typer.echo(f"\nVisualizations:")
            for name, path in artifacts.visualizations.items():
                typer.echo(f"  {name}: {path}")
    
    if result.output_path:
        typer.echo(f"\nFull scored dataset: {result.output_path}")


@app.command("granger-causality")
def granger_causality(
    data_dir: Optional[Path] = typer.Option(
        None,
        "--data-dir",
        help="Directory containing SQLite database. Defaults to configured data dir.",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        help="Directory where causality reports will be written. Defaults to data/causality.",
    ),
    max_lag: int = typer.Option(
        7,
        "--max-lag",
        min=1,
        max=30,
        help="Maximum lag (days) to test for Granger causality.",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    ),
) -> None:
    """Analyze Granger causality to detect if one marketplace's prices predict another's."""

    configure_logging(getattr(logging, log_level.upper(), logging.INFO))

    from .timeseries.causality import generate_causality_report

    # Resolve paths
    settings = load_settings()
    data_path = data_dir or settings.data_dir
    output_path = output_dir or (data_path / "causality")
    db_path = data_path / "listings.sqlite"

    if not db_path.exists():
        typer.echo(f"Error: SQLite database not found at {db_path}")
        raise typer.Exit(code=1)

    typer.echo(f"Running Granger causality analysis with max lag = {max_lag} days...")
    
    try:
        report_path = generate_causality_report(
            db_path=db_path,
            output_dir=output_path,
            max_lag=max_lag,
        )
        
        typer.echo(f"\n✅ Causality analysis complete!")
        typer.echo(f"📊 Report: {report_path}")
        typer.echo(f"📁 Lead-lag relationships: {output_path}/lead_lag_relationships_*.csv")
        
    except ImportError as e:
        typer.echo(f"Error: {e}")
        typer.echo("Install statsmodels: pip install statsmodels")
        raise typer.Exit(code=1)
    except Exception as e:
        typer.echo(f"Error: {e}")
        raise typer.Exit(code=1)


@app.command("buying-guide")
def buying_guide(
    data_dir: Optional[Path] = typer.Option(
        None,
        "--data-dir",
        help="Directory containing SQLite database. Defaults to configured data dir.",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        help="Directory where buying guide will be written. Defaults to data/buying_guide.",
    ),
    categories: Optional[list[str]] = typer.Option(
        None,
        "--category",
        "-c",
        help="Specific categories to analyze (default: all).",
    ),
    plot_trends: bool = typer.Option(
        False,
        "--plot-trends",
        help="Generate trend plots for each category.",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    ),
) -> None:
    """Generate optimal buying time recommendations based on historical price trends."""

    configure_logging(getattr(logging, log_level.upper(), logging.INFO))

    from .timeseries.buying_predictor import generate_buying_guide, OptimalBuyingTimePredictor

    # Resolve paths
    settings = load_settings()
    data_path = data_dir or settings.data_dir
    output_path = output_dir or (data_path / "buying_guide")
    db_path = data_path / "listings.sqlite"

    if not db_path.exists():
        typer.echo(f"Error: SQLite database not found at {db_path}")
        raise typer.Exit(code=1)

    typer.echo("Analyzing historical price trends to find optimal buying windows...")
    
    try:
        report_path = generate_buying_guide(
            db_path=db_path,
            output_dir=output_path,
            categories=categories,
        )
        
        typer.echo(f"\n✅ Buying guide generated!")
        typer.echo(f"📅 Buying calendar: {output_path}/buying_calendar_*.csv")
        typer.echo(f"📊 Full guide: {report_path}")
        
        # Generate plots if requested
        if plot_trends:
            import pandas as pd
            import sqlite3
            
            typer.echo("\nGenerating trend plots...")
            predictor = OptimalBuyingTimePredictor(db_path)
            
            if categories is None:
                conn = sqlite3.connect(db_path)
                query = "SELECT DISTINCT search_term FROM listings LIMIT 10"
                df = pd.read_sql_query(query, conn)
                categories = df["search_term"].tolist()
                conn.close()
            
            for category in categories[:5]:  # Limit to 5 plots
                try:
                    plot_path = output_path / f"trends_{category.replace(' ', '_')}.png"
                    predictor.plot_price_trends(category, output_path=plot_path)
                    typer.echo(f"  📈 {category}: {plot_path}")
                except Exception as e:
                    typer.echo(f"  ⚠️  Could not plot {category}: {e}")
        
    except Exception as e:
        typer.echo(f"Error: {e}")
        raise typer.Exit(code=1)


@app.command("train-lstm")
def train_lstm(
    category: str = typer.Argument(..., help="Product category to train on"),
    data_dir: Optional[Path] = typer.Option(
        None,
        "--data-dir",
        help="Directory containing SQLite database. Defaults to configured data dir.",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        help="Directory to save trained model. Defaults to data/models.",
    ),
    store: Optional[str] = typer.Option(
        None,
        "--store",
        help="Optional store filter (amazon, ebay).",
    ),
    sequence_length: int = typer.Option(
        14,
        "--sequence-length",
        min=7,
        max=60,
        help="Number of days in input sequence.",
    ),
    epochs: int = typer.Option(
        50,
        "--epochs",
        min=10,
        max=500,
        help="Training epochs.",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    ),
) -> None:
    """Train LSTM autoencoder for temporal anomaly detection on a product category."""

    configure_logging(getattr(logging, log_level.upper(), logging.INFO))

    from .timeseries.lstm_autoencoder import TimeSeriesAnomalyDetector, LSTMConfig

    # Resolve paths
    settings = load_settings()
    data_path = data_dir or settings.data_dir
    output_path = output_dir or (data_path / "models")
    db_path = data_path / "listings.sqlite"

    if not db_path.exists():
        typer.echo(f"Error: SQLite database not found at {db_path}")
        raise typer.Exit(code=1)

    typer.echo(f"Training LSTM autoencoder for: {category}")
    if store:
        typer.echo(f"Store filter: {store}")
    
    try:
        # Create detector
        config = LSTMConfig(sequence_length=sequence_length, epochs=epochs)
        detector = TimeSeriesAnomalyDetector(db_path=db_path, config=config)
        
        # Train model
        typer.echo("\n🧠 Training model (this may take a few minutes)...")
        history = detector.train_category_model(category, store=store, verbose=1)
        
        # Save model
        model_key = f"{category}_{store}" if store else category
        output_path.mkdir(parents=True, exist_ok=True)
        model_path = output_path / model_key
        detector.save_all_models(output_path)
        
        typer.echo(f"\n✅ Model trained successfully!")
        typer.echo(f"💾 Saved to: {model_path}")
        typer.echo(f"📉 Final loss: {history['loss'][-1]:.6f}")
        typer.echo(f"📉 Final val_loss: {history['val_loss'][-1]:.6f}")
        
    except ImportError as e:
        typer.echo(f"Error: {e}")
        typer.echo("Install TensorFlow: pip install tensorflow scikit-learn")
        raise typer.Exit(code=1)
    except Exception as e:
        typer.echo(f"Error: {e}")
        raise typer.Exit(code=1)


def main() -> None:
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
