"""Base scraper definition and utilities."""

from __future__ import annotations

import logging
import random
import re
import time
from abc import ABC, abstractmethod
from typing import Iterable

import requests
from bs4 import BeautifulSoup

from ..config import Settings, SiteConfig
from ..models import ProductListing, ProductListingList

logger = logging.getLogger(__name__)


class ScraperException(RuntimeError):
    """Raised when a scraper fails to retrieve or parse content."""


class BaseScraper(ABC):
    """Template for marketplace scrapers."""

    def __init__(self, settings: Settings, site_config: SiteConfig):
        self.settings = settings
        self.site_config = site_config
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": settings.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
                "Connection": "keep-alive",
                "Upgrade-Insecure-Requests": "1",
            }
        )

    @property
    def name(self) -> str:
        return self.site_config.name

    def collect(self) -> ProductListingList:
        """Collect and parse listings for the configured site."""

        listings: ProductListingList = []
        for page_index, raw_html in enumerate(self.fetch_pages(), start=1):
            parsed = self.parse_page(raw_html)
            if not parsed:
                self._persist_debug_page(raw_html, page_index)
            listings.extend(parsed)
            if len(listings) >= self.site_config.max_listings:
                break
            self._throttle()
        limited = listings[: self.site_config.max_listings]
        logger.info("%s scraped %d listings", self.name, len(limited))
        return limited

    def fetch_pages(self) -> Iterable[str]:
        """Yield raw HTML documents for the current search term."""

        url = self.build_search_url()
        try:
            response = self.session.get(url, timeout=self.settings.storefront_timeout)
        except requests.RequestException as exc:  # pragma: no cover - network issue
            raise ScraperException(f"{self.name} request failed: {exc}") from exc
        if response.status_code != 200:
            raise ScraperException(
                f"{self.name} returned status {response.status_code} for {url}"
            )
        yield response.text

    def _throttle(self) -> None:
        delay = random.uniform(self.settings.request_delay * 0.8, self.settings.request_delay * 1.2)
        time.sleep(delay)

    @abstractmethod
    def build_search_url(self) -> str:
        """Return the search URL that yields comparable listings."""

    @abstractmethod
    def parse_page(self, html: str) -> ProductListingList:
        """Transform an HTML page into normalized listings."""

    # Helper utilities 
    def make_soup(self, html: str) -> BeautifulSoup:
        return BeautifulSoup(html, "html.parser")

    def normalize_price(self, value: str) -> float:
        cleaned = value.replace(",", "").strip()
        cleaned = re.split(r"\bto\b", cleaned, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        cleaned = re.sub(r"^[^0-9-]*", "", cleaned)
        match = re.search(r"[-+]?[0-9]*\.?[0-9]+", cleaned)
        if not match:
            raise ScraperException(f"Unable to parse price '{value}' for {self.name}")
        number = match.group(0)
        try:
            return float(number)
        except ValueError as exc:
            raise ScraperException(f"Unable to parse price '{value}' for {self.name}") from exc

    def make_listing(self, **kwargs) -> ProductListing:
        return ProductListing(
            store=self.name,
            currency="USD",
            search_term=self.site_config.search_term,
            **kwargs,
        )

    def _persist_debug_page(self, html: str, page_index: int) -> None:
        debug_dir = self.settings.data_dir / "debug"
        try:
            debug_dir.mkdir(parents=True, exist_ok=True)
            debug_path = debug_dir / f"{self.name}_page{page_index}.html"
            debug_path.write_text(html, encoding="utf-8")
            logger.warning(
                "%s yielded zero listings on page %d; saved snapshot to %s",
                self.name,
                page_index,
                debug_path,
            )
        except OSError as exc:  # pragma: no cover - filesystem issues
            logger.error("Failed to persist debug snapshot for %s: %s", self.name, exc)
