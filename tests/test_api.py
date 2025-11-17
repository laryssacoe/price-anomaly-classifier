#!/usr/bin/env python3
"""Test script to verify all API endpoints are working."""

import requests
import json

BASE_URL = "http://localhost:5001/api"

def run_endpoint(name, method, endpoint, data=None):
    """Test a single API endpoint."""
    print(f"\n{'='*60}")
    print(f"Testing: {name}")
    print(f"{'='*60}")
    
    try:
        if method == "GET":
            response = requests.get(f"{BASE_URL}{endpoint}")
        else:
            response = requests.post(f"{BASE_URL}{endpoint}", json=data)
        
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ SUCCESS")
            print(f"Response keys: {list(result.keys())}")
            
            # Print some sample data
            if isinstance(result, dict):
                for key, value in list(result.items())[:3]:
                    if isinstance(value, list) and len(value) > 0:
                        print(f"  {key}: {len(value)} items")
                        print(f"    First item: {value[0] if isinstance(value[0], str) else list(value[0].keys())}")
                    elif isinstance(value, (int, float, str)):
                        print(f"  {key}: {value}")
        else:
            print(f"❌ FAILED")
            print(f"Error: {response.text}")
    except Exception as e:
        print(f"❌ ERROR: {e}")

# Run tests
print("=" * 60)
print("API ENDPOINT TESTS")
print("=" * 60)

run_endpoint("Get Stats", "GET", "/stats")
run_endpoint("Get Categories", "GET", "/categories")
run_endpoint("Get Stores", "GET", "/stores")

run_endpoint("Detect Anomalies (Combined)", "POST", "/anomalies", {
    "method": "combined"
})

run_endpoint("Detect Anomalies (Wireless Earbuds)", "POST", "/anomalies", {
    "method": "combined",
    "category": "wireless earbuds"
})

run_endpoint("Granger Causality", "POST", "/causality", {
    "category": "wireless earbuds",
    "max_lag": 5
})

run_endpoint("Buying Guide (All Categories)", "POST", "/buying-guide", {})

run_endpoint("Buying Guide (Wireless Earbuds)", "POST", "/buying-guide", {
    "category": "wireless earbuds"
})

print(f"\n{'='*60}")
print("TESTS COMPLETE")
print(f"{'='*60}")
