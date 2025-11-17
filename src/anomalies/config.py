from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic.config import ConfigDict


class SiteConfig(BaseModel):
    """
    Per-site scraping configuration.
    """

    name: Literal["amazon", "ebay", "etsy"]
    enabled: bool = True
    search_term: str = Field(
        default="wireless earbuds",
        description="Default search query for development runs.",
    )
    max_listings: int = Field(
        default=50,
        ge=1,
        le=500,
        description="Maximum number of listings to collect per run.",
    )

class Settings(BaseModel):
    """
    Global settings loaded at runtime.
    """

    data_dir: Path = Field(
        default_factory=lambda: Path.cwd() / "data",
        description="Directory used to persist raw and processed artifacts.",
    )
    store_configs: list[SiteConfig] = Field(
        default_factory=lambda: [
            SiteConfig(name="amazon"),
            SiteConfig(name="ebay"),
            SiteConfig(name="etsy"),
        ],
        description="Per-store scraping parameters.",
    )
    storefront_timeout: float = Field(
        default=30.0,
        description="Timeout (seconds) for storefront page loads.",
    )
    request_delay: float = Field(
        default=2.5,
        description="Delay (seconds) between repeated requests to the same domain.",
    )
    browser_render_delay: float = Field(
        default=3.0,
        ge=0.0,
        description="Extra delay (seconds) after Playwright finishes navigation to allow dynamic content to render.",
    )
    user_agent: str = Field(
        default="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/118.0 Safari/537.36",
        description="Default user-agent header for HTTP requests.",
    )

    model_config = ConfigDict(str_strip_whitespace=True, str_min_length=1, frozen=True)


def load_settings() -> Settings:
    """Return application settings with directories ensured."""

    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings
