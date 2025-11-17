#!/usr/bin/env python3
"""Generate synthetic historical price data for backfill testing."""

import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

# Product catalog with realistic pricing
PRODUCT_CATALOG = {
    "wireless earbuds": [
        ("Apple AirPods Pro", "amazon", 199.0, 249.0),
        ("Sony WF-1000XM4", "amazon", 229.0, 279.0),
        ("Samsung Galaxy Buds Pro", "ebay", 149.0, 199.0),
        ("Jabra Elite 85t", "ebay", 179.0, 229.0),
        ("Bose QuietComfort Earbuds", "amazon", 249.0, 299.0),
    ],
    "noise cancelling headphones": [
        ("Sony WH-1000XM5", "amazon", 349.0, 399.0),
        ("Bose 700", "ebay", 329.0, 379.0),
        ("Apple AirPods Max", "amazon", 479.0, 549.0),
        ("Sennheiser Momentum 4", "ebay", 299.0, 349.0),
    ],
    "gaming laptop": [
        ("ASUS ROG Strix", "amazon", 1299.0, 1599.0),
        ("MSI Katana 15", "ebay", 999.0, 1299.0),
        ("Lenovo Legion 5", "amazon", 1099.0, 1399.0),
        ("Acer Predator Helios", "ebay", 1199.0, 1499.0),
    ],
    "mechanical keyboard": [
        ("Keychron K2", "amazon", 69.0, 89.0),
        ("Logitech G Pro X", "ebay", 129.0, 149.0),
        ("Corsair K70 RGB", "amazon", 149.0, 179.0),
        ("Razer BlackWidow V3", "ebay", 99.0, 139.0),
    ],
    "4k tv": [
        ("Samsung 55\" QLED", "amazon", 799.0, 999.0),
        ("LG 55\" OLED", "ebay", 1199.0, 1499.0),
        ("Sony 55\" Bravia", "amazon", 899.0, 1099.0),
        ("TCL 55\" 4K", "ebay", 449.0, 599.0),
    ],
    "drone": [
        ("DJI Mini 3 Pro", "amazon", 659.0, 759.0),
        ("DJI Air 2S", "ebay", 899.0, 999.0),
        ("Autel EVO Nano+", "amazon", 649.0, 749.0),
        ("Holy Stone HS720E", "ebay", 279.0, 349.0),
    ],
    "mirrorless camera": [
        ("Sony A7 IV", "amazon", 2399.0, 2499.0),
        ("Canon EOS R6", "ebay", 2299.0, 2499.0),
        ("Fujifilm X-T4", "amazon", 1599.0, 1699.0),
        ("Nikon Z6 II", "ebay", 1799.0, 1999.0),
    ],
}


def generate_price_with_trend(base_min: float, base_max: float, month_offset: int) -> float:
    """Generate a price with seasonal variation and random fluctuation."""
    # Seasonal trend: prices drop slightly in summer, rise for holidays
    seasonal_factor = 1.0
    if month_offset in [0, 1]:  # May-June: slight discount
        seasonal_factor = 0.95
    elif month_offset in [4, 5]:  # Sept-Oct: back-to-school/holiday prep
        seasonal_factor = 1.05
    
    base_price = random.uniform(base_min, base_max)
    price = base_price * seasonal_factor
    
    # Add random daily fluctuation ±5%
    daily_variance = random.uniform(0.95, 1.05)
    return round(price * daily_variance, 2)


def generate_historical_data(
    start_date: datetime,
    end_date: datetime,
    output_dir: Path,
    samples_per_day: int = 3,
) -> None:
    """Generate synthetic historical price data."""
    
    output_dir.mkdir(parents=True, exist_ok=True)
    current_date = start_date
    file_count = 0
    
    while current_date <= end_date:
        listings = []
        month_offset = (current_date.month - start_date.month) + (current_date.year - start_date.year) * 12
        
        for search_term, products in PRODUCT_CATALOG.items():
            for _ in range(samples_per_day):
                # Pick random products from this category
                num_products = min(random.randint(2, 4), len(products))
                for product_name, store, price_min, price_max in random.sample(products, num_products):
                    price = generate_price_with_trend(price_min, price_max, month_offset)
                    
                    listing = {
                        "product_id": f"{store}_{hash(product_name) % 1000000:06d}",
                        "name": product_name,
                        "store": store,
                        "price": price,
                        "currency": "USD",
                        "url": f"https://{store}.com/product/{hash(product_name) % 1000000}",
                        "category": None,
                        "seller": random.choice(["Official Store", "Verified Seller", None]),
                        "collected_at": current_date.isoformat() + "Z",
                        "raw_price": f"${price:.2f}",
                        "search_term": search_term,
                    }
                    listings.append(listing)
        
        # Save to CSV
        timestamp = current_date.strftime("%Y%m%d_%H%M%S")
        csv_path = output_dir / f"historical_listings_{timestamp}.csv"
        df = pd.DataFrame(listings)
        df.to_csv(csv_path, index=False)
        
        file_count += 1
        print(f"Generated {csv_path.name} with {len(listings)} listings")
        
        # Move to next collection time (every 8 hours for realistic sampling)
        current_date += timedelta(hours=8)
    
    print(f"\nGenerated {file_count} historical files from {start_date.date()} to {end_date.date()}")


if __name__ == "__main__":
    # Generate 6 months of historical data (May 1 - Nov 4, 2025)
    start = datetime(2025, 5, 1, 0, 0, 0)
    end = datetime(2025, 11, 4, 0, 0, 0)
    output = Path("data/historical")
    
    generate_historical_data(start, end, output, samples_per_day=3)
    print(f"\nTo ingest all historical files, run:")
    print(f"  for file in data/historical/*.csv; do")
    print(f"    .venv/bin/price-scrape ingest-backfill \"$file\" --log-level INFO")
    print(f"  done")
