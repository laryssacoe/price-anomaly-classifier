from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

try:  # pragma: no cover - exercised in environments with pandera installed
    import pandera.pandas as pa
    from pandera.typing import Series as PanderaSeries
except ImportError:  # pragma: no cover - fallback path for lightweight environments
    pa = None
    PanderaSeries = Any  # type: ignore[assignment]


if pa is None:
    class ProductListingSchema:  # type: ignore[override]
        """
        Fallback schema that performs no runtime validation.
        """

        _warned = False

        @staticmethod
        def validate(df: pd.DataFrame) -> pd.DataFrame:
            if not ProductListingSchema._warned:
                logger.warning(
                    "pandera is not installed; skipping dataframe validation. Install 'pandera' for stricter checks."
                )
                ProductListingSchema._warned = True
            return df

else:
    class ProductListingSchema(pa.DataFrameModel):
        product_id: PanderaSeries[str]
        name: PanderaSeries[str]
        store: PanderaSeries[str]
        price: PanderaSeries[float] = pa.Field(gt=0)
        currency: PanderaSeries[str] = pa.Field(str_length=3)
        url: PanderaSeries[str]
        category: PanderaSeries[str] = pa.Field(nullable=True)
        seller: PanderaSeries[str] = pa.Field(nullable=True)
        collected_at: PanderaSeries[pd.Timestamp]
        raw_price: PanderaSeries[str] = pa.Field(nullable=True)
        search_term: PanderaSeries[str] = pa.Field(nullable=True)

        class Config:
            coerce = True
            strict = True
