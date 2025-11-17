from __future__ import annotations

from pathlib import Path

import pandas as pd

from anomalies.analysis.report import generate_report


def _make_sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "product_id": ["abc123", "def456", "ghi789"],
            "name": ["Widget A", "Widget B", "Widget C"],
            "store": ["amazon", "amazon", "ebay"],
            "price": [19.99, 42.5, 15.0],
            "currency": ["USD", "USD", "USD"],
            "url": [
                "https://example.com/a",
                "https://example.com/b",
                "https://example.com/c",
            ],
            "category": ["Gadgets", "Gadgets", "Accessories"],
            "seller": ["SellerOne", "SellerTwo", None],
            "collected_at": [
                "2025-01-01 00:00:00",
                "2025-01-01 00:05:00",
                "2025-01-01 00:10:00",
            ],
            "raw_price": ["$19.99", "$42.50", "$15.00"],
            "search_term": ["wireless earbuds", "wireless earbuds", "wireless earbuds"],
        }
    )


def test_generate_report_creates_artifacts(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    csv_path = data_dir / "raw_listings_20250101_000000.csv"
    _make_sample_dataframe().to_csv(csv_path, index=False)

    output_dir = tmp_path / "reports"
    artifacts = generate_report(csv_path=csv_path, output_dir=output_dir, data_dir=data_dir)

    assert artifacts.pretty_csv.exists()
    pretty_df = pd.read_csv(artifacts.pretty_csv)
    assert "Product" in pretty_df.columns
    assert pretty_df.shape[0] == 3

    assert artifacts.summary_markdown.exists()
    summary_text = artifacts.summary_markdown.read_text(encoding="utf-8")
    assert "Total listings" in summary_text
    assert "Price statistics by store" in summary_text
    assert "Sample listing" in summary_text
    assert "SellerOne" in summary_text

    for fig in artifacts.figures:
        assert fig.exists()
        assert fig.stat().st_size > 0
