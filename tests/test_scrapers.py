from __future__ import annotations

from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from anomalies.config import Settings, SiteConfig
from anomalies.scrapers.amazon import AmazonScraper
from anomalies.scrapers.ebay import EbayScraper
from anomalies.scrapers.etsy import EtsyScraper


def load_fixture(name: str) -> str:
    fixture_path = Path(__file__).parent / "fixtures" / name
    return fixture_path.read_text(encoding="utf-8")


def make_settings_and_config(store: str) -> tuple[Settings, SiteConfig]:
    settings = Settings()
    site_config = SiteConfig(name=store, search_term="wireless earbuds", max_listings=10)
    return settings, site_config


def test_ebay_parser_extracts_listing(monkeypatch):
    settings, site_config = make_settings_and_config("ebay")
    scraper = EbayScraper(settings, site_config)

    html = load_fixture("ebay_listing.html")

    monkeypatch.setattr(scraper, "fetch_pages", lambda: [html])
    monkeypatch.setattr(scraper, "_throttle", lambda: None)

    listings = scraper.collect()

    assert len(listings) == 1
    listing = listings[0]
    assert listing.store == "ebay"
    assert listing.price == 59.99
    assert listing.product_id == "1234567890"


def test_ebay_parser_extracts_modern_card_listing(monkeypatch):
    settings, site_config = make_settings_and_config("ebay")
    scraper = EbayScraper(settings, site_config)

    html = load_fixture("ebay_listing_modern.html")

    monkeypatch.setattr(scraper, "fetch_pages", lambda: [html])
    monkeypatch.setattr(scraper, "_throttle", lambda: None)

    listings = scraper.collect()

    assert len(listings) == 1
    listing = listings[0]
    assert listing.store == "ebay"
    assert listing.price == 89.99
    assert listing.product_id == "2500219655424533"
    assert listing.seller == "ModernSeller"


def test_normalize_price_handles_non_usd_currency():
    settings, site_config = make_settings_and_config("ebay")
    scraper = EbayScraper(settings, site_config)

    assert scraper.normalize_price("NT$ 1,148") == 1148.0
    assert scraper.normalize_price("NT$739 to NT$ 1,000") == 739.0


def test_amazon_parser_extracts_listing(monkeypatch):
    settings, site_config = make_settings_and_config("amazon")
    scraper = AmazonScraper(settings, site_config)

    html = load_fixture("amazon_listing.html")

    monkeypatch.setattr(scraper, "fetch_pages", lambda: [html])
    monkeypatch.setattr(scraper, "_throttle", lambda: None)

    listings = scraper.collect()

    assert len(listings) == 1
    listing = listings[0]
    assert listing.product_id == "B012345678"
    assert listing.price == 129.99
    assert listing.store == "amazon"
    assert str(listing.url) == "https://www.amazon.com/dp/B012345678"
    assert listing.seller == "SuperSeller"
    assert listing.category == "Best Seller"


def test_amazon_parser_handles_modern_results(monkeypatch):
    settings, site_config = make_settings_and_config("amazon")
    scraper = AmazonScraper(settings, site_config)

    html = load_fixture("amazon_modern_listing.html")

    monkeypatch.setattr(scraper, "fetch_pages", lambda: [html])
    monkeypatch.setattr(scraper, "_throttle", lambda: None)

    listings = scraper.collect()

    assert len(listings) == 2
    first, second = listings
    assert first.product_id == "B0FNCSTNSV"
    assert first.price == 16.99
    assert first.category == "Overall Pick"
    assert first.seller == "5.0"

    assert second.product_id == "B0FM2G3QCQ"
    assert second.price == 23.98
    assert second.category == "With Prime"
    assert second.seller == "Top Battery Pick"


def test_etsy_parser_extracts_listing(monkeypatch):
    settings, site_config = make_settings_and_config("etsy")
    scraper = EtsyScraper(settings, site_config)

    html = load_fixture("etsy_listing.html")

    monkeypatch.setattr(scraper, "fetch_pages", lambda: [html])
    monkeypatch.setattr(scraper, "_throttle", lambda: None)

    listings = scraper.collect()

    assert len(listings) == 1
    listing = listings[0]
    assert listing.product_id == "handmade-ceramic-mug"
    assert listing.price == 45.0
    assert listing.store == "etsy"
    assert str(listing.url) == "https://www.etsy.com/listing/123456789/handmade-ceramic-mug"
    assert listing.seller == "CozyCraftsShop"
    assert listing.category == "Kitchen & Dining"
