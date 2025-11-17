from __future__ import annotations

from pathlib import Path

import pandas as pd

from anomalies.analysis.anomaly import score_anomalies


def _write_sample_csv(path: Path, rows: list[dict[str, object]]) -> None:
    dataframe = pd.DataFrame(rows)
    dataframe.to_csv(path, index=False)


def test_score_anomalies_generates_ranked_output(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    _write_sample_csv(
        data_dir / "raw_listings_20240101_000000.csv",
        [
            {
                "product_id": "a1",
                "name": "Alpha",
                "store": "amazon",
                "price": 10.0,
                "seller": 4.5,
                "category": "Limited time deal",
                "search_term": "widget",
            },
            {
                "product_id": "a2",
                "name": "Beta",
                "store": "amazon",
                "price": 12.0,
                "seller": 4.0,
                "category": "",
                "search_term": "widget",
            },
            {
                "product_id": "a3",
                "name": "Gamma",
                "store": "amazon",
                "price": 30.0,
                "seller": 3.5,
                "category": "",
                "search_term": "widget",
            },
        ],
    )

    _write_sample_csv(
        data_dir / "raw_listings_20240102_000000.csv",
        [
            {
                "product_id": "b1",
                "name": "Delta",
                "store": "ebay",
                "price": 25.0,
                "seller": 4.6,
                "category": "",
                "search_term": "widget",
            },
            {
                "product_id": "b2",
                "name": "Epsilon",
                "store": "ebay",
                "price": 100.0,
                "seller": 4.1,
                "category": "",
                "search_term": "widget",
            },
        ],
    )

    output_dir = tmp_path / "anomalies"
    artifacts = score_anomalies(data_dir=data_dir, output_dir=output_dir, top_k_summary=3)

    assert artifacts.scores_csv.exists()
    scored = pd.read_csv(artifacts.scores_csv)
    assert {"anomaly_score", "store_median_price", "price_mad_score"}.issubset(scored.columns)
    assert scored.shape[0] == 5

    top = artifacts.top_anomalies
    assert not top.empty
    assert top.shape[0] == 3
    assert top.iloc[0]["anomaly_score"] >= top.iloc[-1]["anomaly_score"]

    assert output_dir.exists()
