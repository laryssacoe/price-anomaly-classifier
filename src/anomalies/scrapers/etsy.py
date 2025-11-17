"""Etsy scraper implementation."""

from __future__ import annotations

import hashlib
import logging
from typing import List

from .base import BaseScraper, ScraperException
from ..models import ProductListing, ProductListingList

logger = logging.getLogger(__name__)


class EtsyScraper(BaseScraper):
    """Scrape Etsy public listings."""

    BASE_URL = "https://www.etsy.com"

    def build_search_url(self) -> str:
        term = self.site_config.search_term.replace(" ", "+")
        return f"{self.BASE_URL}/search?q={term}&explicit=1"

    def fetch_pages(self):  # type: ignore[override]
        search_url = self.build_search_url()
        logger.info("Navigating Etsy search: %s", search_url)
        html: str | None = None

        try:
            try:
                from playwright.sync_api import (
                    TimeoutError as PlaywrightTimeoutError,
                    sync_playwright,
                )
            except ImportError:
                logger.info(
                    "Playwright is not installed; using requests fallback for Etsy scraping."
                )
                return list(super().fetch_pages())

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                try:
                    context = browser.new_context(user_agent=self.settings.user_agent)
                    page = context.new_page()
                    response = page.goto(
                        search_url,
                        wait_until="domcontentloaded",
                        timeout=self.settings.storefront_timeout * 1000,
                    )
                    if response and response.status >= 400:
                        raise ScraperException(
                            f"Etsy returned HTTP {response.status} during navigation."
                        )
                    page.wait_for_load_state("networkidle")
                    page.wait_for_timeout(int(self.settings.browser_render_delay * 1000))
                    html = page.content()
                finally:
                    browser.close()
        except PlaywrightTimeoutError as exc:
            raise ScraperException(f"Etsy Playwright navigation timed out: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Playwright navigation for Etsy failed (%s); falling back to requests session.",
                exc,
            )

        if html:
            if "access denied" in html.lower() or "verify you are a human" in html.lower():
                raise ScraperException(
                    "Etsy blocked the request. Use authenticated cookies or a proxy and increase request delays."
                )
            return [html]

        return list(super().fetch_pages())

    def parse_page(self, html: str) -> ProductListingList:
        soup = self.make_soup(html)
        results: List[ProductListing] = []
        for item in soup.select("li.wt-list-hero"):
            title_tag = item.select_one("h3.wt-text-truncate")
            price_tag = item.select_one("span.currency-value")
            url_tag = item.select_one("a.listing-link")
            if not title_tag or not price_tag or not url_tag:
                continue
            url = url_tag.get("href", "").split("?")[0]
            if not url:
                continue
            raw_price = price_tag.get_text(strip=True)
            try:
                price = self.normalize_price(raw_price)
            except Exception:  # noqa: BLE001
                continue
            listing_id = url.split("/")[-1]
            if not listing_id:
                listing_id = hashlib.md5(url.encode(), usedforsecurity=False).hexdigest()
            shop_tag = item.select_one("p.wt-text-caption")
            category_tag = item.select_one("p.wt-text-caption-subtle")
            results.append(
                self.make_listing(
                    product_id=listing_id,
                    name=title_tag.get_text(strip=True),
                    price=price,
                    url=url,
                    seller=shop_tag.get_text(strip=True) if shop_tag else None,
                    category=category_tag.get_text(strip=True) if category_tag else None,
                    raw_price=raw_price,
                )
            )
        return results
