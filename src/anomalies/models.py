"""Data models shared across the scraping pipeline."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Optional

from pydantic import BaseModel, Field, HttpUrl, field_validator


class ProductListing(BaseModel):
    """Normalized representation of a product listing."""

    product_id: str = Field(..., description="Store-specific identifier if available.")
    name: str = Field(..., min_length=1, description="Title of the listing.")
    store: str = Field(..., min_length=2, description="Source marketplace name.")
    price: float = Field(..., gt=0.0, description="Price converted to target currency.")
    currency: str = Field(..., min_length=3, max_length=3, description="ISO currency code.")
    url: HttpUrl = Field(..., description="Canonical URL of the listing.")
    category: Optional[str] = Field(
        default=None,
        description="Optional high-level category or taxonomy label.",
    )
    seller: Optional[str] = Field(
        default=None,
        description="Optional seller or brand name extracted from the listing.",
    )
    collected_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="UTC timestamp when the listing was collected.",
    )
    raw_price: Optional[str] = Field(
        default=None,
        description="Unparsed price string before normalization.",
    )
    search_term: Optional[str] = Field(
        default=None,
        description="Search query used when retrieving the listing.",
    )

    @field_validator("currency")
    def currency_uppercase(cls, value: str) -> str:
        return value.upper()

    @field_validator("product_id")
    def product_id_trim(cls, value: str) -> str:
        return value.strip()

    @field_validator("name", "store")
    def strip_text(cls, value: str) -> str:
        return value.strip()


ProductListingList = list[ProductListing]
