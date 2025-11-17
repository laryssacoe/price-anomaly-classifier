from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Type

import pandas as pd

from .config import Settings, load_settings
from .models import ProductListing, ProductListingList
from .scrapers.amazon import AmazonScraper
from .scrapers.base import BaseScraper, ScraperException
from .scrapers.ebay import EbayScraper
from .scrapers.etsy import EtsyScraper
from .storage.persistence import PersistedArtifacts, persist_artifacts
from .validation import ProductListingSchema

logger = logging.getLogger(__name__)

SCRAPER_REGISTRY: Dict[str, Type[BaseScraper]] = {
    "amazon": AmazonScraper,
    "ebay": EbayScraper,
    "etsy": EtsyScraper,
}


def build_scrapers(settings: Settings) -> Iterable[BaseScraper]:
    for site_config in settings.store_configs:
        if not site_config.enabled:
            logger.info("Skipping disabled scraper for %s", site_config.name)
            continue
        scraper_cls = SCRAPER_REGISTRY.get(site_config.name)
        if scraper_cls is None:
            logger.warning("No scraper registered for %s", site_config.name)
            continue
        yield scraper_cls(settings, site_config)


def run_scrape(
    settings: Settings | None = None,
    *,
    persist: bool = True,
    raise_on_empty: bool = True,
) -> PersistedArtifacts:
    """
    Run all enabled scrapers and persist the combined dataset.
    """

    settings = settings or load_settings()
    all_listings: List[ProductListing] = []
    for scraper in build_scrapers(settings):
        logger.info("Running scraper: %s", scraper.name)
        try:
            all_listings.extend(scraper.collect())
        except ScraperException as exc:
            logger.error("%s scraper failed: %s", scraper.name, exc)
            continue
    if not all_listings:
        if raise_on_empty:
            raise RuntimeError("No listings collected; see logs for details.")
        logger.warning("No listings collected; returning empty artifact.")
        empty_df = pd.DataFrame(columns=list(ProductListing.model_fields.keys()))
        if persist:
            artifacts = persist_artifacts(empty_df, settings)
        else:
            artifacts = PersistedArtifacts(
                dataframe=empty_df,
                parquet_path=None,
                sqlite_path=None,
                csv_path=None,
            )
        return artifacts

    df = pd.DataFrame([listing.model_dump(mode="json") for listing in all_listings])
    ProductListingSchema.validate(df)
    if persist and not df.empty:
        artifacts = persist_artifacts(df, settings)
    else:
        artifacts = PersistedArtifacts(
            dataframe=df,
            parquet_path=None,
            sqlite_path=None,
            csv_path=None,
        )
    logger.info(
        "Collected %d listings across %d stores", len(df.index), df["store"].nunique()
    )
    return artifacts
