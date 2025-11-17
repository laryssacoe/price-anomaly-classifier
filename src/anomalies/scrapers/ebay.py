"""eBay scraper implementation."""

from __future__ import annotations

import hashlib
import logging
from typing import List, Set

from .base import BaseScraper, ScraperException
from ..models import ProductListing, ProductListingList

logger = logging.getLogger(__name__)


class EbayScraper(BaseScraper):
    """Scrape public search results from eBay."""

    BASE_URL = "https://www.ebay.com"

    def build_search_url(self) -> str:
        term = self.site_config.search_term.replace(" ", "+")
        return f"{self.BASE_URL}/sch/i.html?_nkw={term}&_sop=12"

    def fetch_pages(self):  # type: ignore[override]
        search_url = self.build_search_url()
        logger.info("Navigating eBay search: %s", search_url)
        html: str | None = None

        try:
            try:
                from playwright.sync_api import (
                    TimeoutError as PlaywrightTimeoutError,
                    sync_playwright,
                )
            except ImportError:
                logger.info(
                    "Playwright is not installed; using requests fallback for eBay scraping."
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
                            f"eBay returned HTTP {response.status} during navigation."
                        )
                    page.wait_for_load_state("networkidle")
                    page.wait_for_timeout(int(self.settings.browser_render_delay * 1000))
                    html = page.content()
                finally:
                    browser.close()
        except PlaywrightTimeoutError as exc:
            raise ScraperException(f"eBay Playwright navigation timed out: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Playwright navigation for eBay failed (%s); falling back to requests session.",
                exc,
            )

        if html:
            if "Pardon Our Interruption" in html or "Checking your browser" in html:
                raise ScraperException(
                    "eBay returned a bot-detection challenge. Reduce scraping frequency or configure a trusted proxy."
                )
            return [html]

        return list(super().fetch_pages())

    def parse_page(self, html: str) -> ProductListingList:
        soup = self.make_soup(html)
        results: List[ProductListing] = []
        items = soup.select("li.s-item[data-view*='iid'], li.s-card[data-listingid]")
        if not items:
            items = soup.select("li.s-item, li.s-card")

        seen_ids: Set[str] = set()
        for item in items:
            title_tag = (
                item.select_one("h3.s-item__title")
                or item.select_one("div.s-item__title span")
                or item.select_one("div.s-card__title span.su-styled-text")
                or item.select_one("div.s-card__title")
            )
            if not title_tag:
                continue

            title = title_tag.get_text(strip=True)
            if not title:
                continue

            title_lower = title.lower()
            if "shop on ebay" in title_lower or title_lower == "sponsored":
                continue

            price_tag = (
                item.select_one("span.s-item__price")
                or item.select_one("span.s-item__price span")
                or item.select_one("span.s-card__price")
                or item.select_one("div.s-card__attribute-row span.su-styled-text.primary")
            )
            url_tag = item.select_one("a.s-item__link") or item.select_one("a.s-card__link")

            if not price_tag or not url_tag:
                continue

            raw_price = price_tag.get_text(" ", strip=True)
            url = url_tag.get("href", "").strip()

            if not raw_price or not url:
                continue

            try:
                price = self.normalize_price(raw_price)
            except ScraperException:  # pragma: no cover - defensive, should rarely trigger
                logger.debug("Skipping eBay listing with unparseable price", exc_info=True)
                continue

            item_id = self._resolve_listing_id(item, url)
            if item_id in seen_ids:
                continue
            seen_ids.add(item_id)

            seller_tag = (
                item.select_one("span.s-item__seller-info-text")
                or item.select_one("div.s-card__seller span")
                or item.select_one("div.s-card__footer span.su-styled-text")
            )

            results.append(
                self.make_listing(
                    product_id=item_id,
                    name=title,
                    price=price,
                    url=url,
                    seller=seller_tag.get_text(strip=True) if seller_tag else None,
                    category=None,
                    raw_price=raw_price,
                )
            )
        return results

    def _resolve_listing_id(self, item, url: str) -> str:
        listing_id = (item.get("data-listingid") or item.get("data-id") or "").strip()
        if listing_id:
            return listing_id

        path = url.split("?")[0].rstrip("/")
        if path:
            slug = path.split("/")[-1]
            if slug:
                return slug

        return hashlib.md5(url.encode(), usedforsecurity=False).hexdigest()
