"""Amazon search scraper with defensive parsing."""

from __future__ import annotations

import hashlib
import logging
from typing import List

from .base import BaseScraper, ScraperException
from ..models import ProductListing, ProductListingList

logger = logging.getLogger(__name__)


class AmazonScraper(BaseScraper):
    """Leverage Playwright to capture Amazon search results."""

    BASE_URL = "https://www.amazon.com/s"

    def build_search_url(self) -> str:
        return f"{self.BASE_URL}?k={self.site_config.search_term.replace(' ', '+')}"

    def fetch_pages(self):  # type: ignore[override]
        """Use Playwright for dynamic rendering before delegating to parser."""

        search_url = self.build_search_url()
        logger.info("Navigating Amazon search: %s", search_url)
        try:
            try:
                from playwright.sync_api import sync_playwright
            except ImportError as import_err:  # pragma: no cover - exercised via integration
                raise ScraperException(
                    "Playwright is required for Amazon scraping. Install it with 'pip install playwright' "
                    "and run 'playwright install'."
                ) from import_err

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(user_agent=self.settings.user_agent)
                page = context.new_page()
                page.goto(search_url, timeout=self.settings.storefront_timeout * 1000)
                page.wait_for_timeout(int(self.settings.browser_render_delay * 1000))
                html = page.content()
                browser.close()
        except Exception as exc:  # noqa: BLE001
            raise ScraperException(f"Amazon Playwright navigation failed: {exc}") from exc
        yield html

    def parse_page(self, html: str) -> ProductListingList:
        soup = self.make_soup(html)
        results: List[ProductListing] = []
        for item in soup.select("div.s-result-item[data-component-type='s-search-result']"):
            asin = item.get("data-asin")
            title_container = item.select_one("h2")
            title_tag = item.select_one("h2 span")
            price_tag = item.select_one("span.a-price span.a-offscreen")
            price_whole = item.select_one("span.a-price-whole")
            price_fraction = item.select_one("span.a-price-fraction")
            link_tag = title_container.find_parent("a") if title_container else None
            if not link_tag:
                link_tag = item.select_one("a.a-link-normal")
            if not title_tag or (not price_tag and not price_whole) or not link_tag:
                continue
            if price_tag:
                raw_price = price_tag.get_text(strip=True)
            else:
                raw_price = price_whole.get_text(strip=True).replace(".", "")
                if price_fraction:
                    raw_price = f"{raw_price}.{price_fraction.get_text(strip=True)}"
            try:
                price = self.normalize_price(raw_price)
            except ScraperException:
                continue
            url = link_tag.get("href", "")
            if url and not url.startswith("http"):
                url = f"https://www.amazon.com{url}"
            if not url:
                continue
            product_id = asin or hashlib.md5(url.encode(), usedforsecurity=False).hexdigest()
            seller_tag = item.select_one("span.a-size-small.a-color-base")
            badge_tag = item.select_one("span.a-badge-text")
            results.append(
                self.make_listing(
                    product_id=product_id,
                    name=title_tag.get_text(strip=True),
                    price=price,
                    url=url,
                    seller=seller_tag.get_text(strip=True) if seller_tag else None,
                    category=badge_tag.get_text(strip=True) if badge_tag else None,
                    raw_price=raw_price,
                )
            )
        return results
