from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pandas as pd
from typer.testing import CliRunner

from anomalies import cli
from anomalies.config import Settings, SiteConfig
from anomalies.models import ProductListing
from anomalies.pipeline import PersistedArtifacts, run_scrape
from anomalies.storage.persistence import persist_artifacts


def test_run_scrape_returns_empty_when_allowed(monkeypatch, tmp_path: Path) -> None:
    class EmptyScraper:
        name = "empty"

        def collect(self):
            return []

    def fake_build_scrapers(_: Settings) -> Iterator[EmptyScraper]:
        return iter([EmptyScraper()])

    monkeypatch.setattr(
        "price_anomaly_classifier.pipeline.build_scrapers",
        fake_build_scrapers,
    )

    settings = Settings(data_dir=tmp_path, store_configs=[SiteConfig(name="ebay")])

    artifacts = run_scrape(settings=settings, persist=False, raise_on_empty=False)

    assert artifacts.dataframe.empty
    assert artifacts.parquet_path is None
    assert artifacts.sqlite_path is None
    assert artifacts.csv_path is None


def test_cli_reports_empty_dataset(monkeypatch, tmp_path: Path) -> None:
    runner = CliRunner()

    settings = Settings(data_dir=tmp_path, store_configs=[SiteConfig(name="ebay")])

    csv_path = tmp_path / "raw_listings_placeholder.csv"
    csv_path.write_text("", encoding="utf-8")

    empty_df = pd.DataFrame(columns=list(ProductListing.model_fields.keys()))
    empty_artifact = PersistedArtifacts(
        dataframe=empty_df,
        parquet_path=None,
        sqlite_path=None,
        csv_path=csv_path,
    )

    monkeypatch.setattr("price_anomaly_classifier.cli.load_settings", lambda: settings)
    monkeypatch.setattr(
        "price_anomaly_classifier.cli.run_scrape",
        lambda **kwargs: empty_artifact,
    )

    result = runner.invoke(cli.app, ["scrape", "--site", "ebay"])

    assert result.exit_code == 1
    assert "No listings were collected" in result.output
    assert str(csv_path) in result.output


def test_persist_artifacts_writes_csv(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, store_configs=[SiteConfig(name="amazon")])
    listing = ProductListing(
        product_id="abc123",
        name="Test Product",
        store="amazon",
        price=19.99,
        currency="USD",
        url="https://example.com/product/abc123",
        category="Electronics",
        seller="ACME",
        raw_price="$19.99",
        search_term="wireless earbuds",
    )
    df = pd.DataFrame([listing.model_dump(mode="json")])

    artifacts = persist_artifacts(df, settings)

    assert artifacts.csv_path is not None
    assert artifacts.csv_path.exists()
    assert artifacts.parquet_path is not None and artifacts.parquet_path.exists()
    assert artifacts.sqlite_path is not None and artifacts.sqlite_path.exists()

    csv_df = pd.read_csv(artifacts.csv_path)
    assert csv_df.iloc[0]["product_id"] == "abc123"


def test_persist_artifacts_writes_empty_csv(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, store_configs=[SiteConfig(name="amazon")])
    empty_df = pd.DataFrame(columns=list(ProductListing.model_fields.keys()))

    artifacts = persist_artifacts(empty_df, settings)

    assert artifacts.csv_path is not None and artifacts.csv_path.exists()
    assert artifacts.parquet_path is not None and artifacts.parquet_path.exists()
    assert artifacts.sqlite_path is not None and artifacts.sqlite_path.exists()

    csv_df = pd.read_csv(artifacts.csv_path)
    assert csv_df.empty


def test_cli_scrape_batch_runs_multiple_times(monkeypatch, tmp_path: Path) -> None:
    runner = CliRunner()

    settings = Settings(data_dir=tmp_path, store_configs=[SiteConfig(name="ebay")])
    monkeypatch.setattr("price_anomaly_classifier.cli._prepare_settings", lambda **kwargs: settings)
    monkeypatch.setattr("price_anomaly_classifier.cli.time.sleep", lambda _: None)

    success_artifact = PersistedArtifacts(
        dataframe=pd.DataFrame({"product_id": ["abc"], "store": ["ebay"], "price": [10.0], "currency": ["USD"], "name": ["Example"], "url": ["https://example.com"], "category": [None], "seller": [None], "collected_at": ["2025-11-04T00:00:00"], "raw_price": ["$10"], "search_term": ["wireless earbuds"]}),
        parquet_path=tmp_path / "run1.parquet",
        sqlite_path=tmp_path / "listings.sqlite",
        csv_path=tmp_path / "run1.csv",
    )
    success_artifact.parquet_path.touch()
    success_artifact.csv_path.touch()
    success_artifact.sqlite_path.touch()

    empty_artifact = PersistedArtifacts(
        dataframe=pd.DataFrame(),
        parquet_path=None,
        sqlite_path=None,
        csv_path=None,
    )

    runs: list[PersistedArtifacts] = [empty_artifact, success_artifact]

    def fake_run_scrape(*_, **__):
        return runs.pop(0)

    monkeypatch.setattr("price_anomaly_classifier.cli.run_scrape", fake_run_scrape)

    result = runner.invoke(
        cli.app,
        [
            "scrape-batch",
            "--runs",
            "2",
            "--interval",
            "0",
            "--site",
            "ebay",
        ],
    )

    assert result.exit_code == 0
    assert "[Run 1/2] No listings were collected" in result.output
    assert "[Run 2/2] Collected" in result.output


def test_cli_scrape_batch_returns_error_when_all_empty(monkeypatch, tmp_path: Path) -> None:
    runner = CliRunner()

    settings = Settings(data_dir=tmp_path, store_configs=[SiteConfig(name="ebay")])
    monkeypatch.setattr("price_anomaly_classifier.cli._prepare_settings", lambda **kwargs: settings)
    monkeypatch.setattr("price_anomaly_classifier.cli.time.sleep", lambda _: None)

    empty_artifact = PersistedArtifacts(
        dataframe=pd.DataFrame(),
        parquet_path=None,
        sqlite_path=None,
        csv_path=None,
    )

    monkeypatch.setattr(
        "price_anomaly_classifier.cli.run_scrape",
        lambda **_: empty_artifact,
    )

    result = runner.invoke(
        cli.app,
        [
            "scrape-batch",
            "--runs",
            "2",
            "--interval",
            "0",
            "--site",
            "ebay",
        ],
    )

    assert result.exit_code == 1
    assert result.output.count("No listings were collected") == 2
