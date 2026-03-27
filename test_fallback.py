#!/usr/bin/env python3
"""Quick test of fallback scoring"""

import pandas as pd
from recommendation import get_recommendations

df = pd.read_csv('styles.csv', on_bad_lines='skip', engine='python')

# Test the problematic query
query = "men casual kurta for college fest"
print(f"Testing: '{query}'\n")

response = get_recommendations(df, query, top_k=3)
results = response['results']

if results:
    print(f"\n✅ SUCCESS: Got {len(results)} results instead of empty!")
    for i, r in enumerate(results, 1):
        print(f"  {i}. {r['productDisplayName'][:50]} (Score: {r['score']})")
else:
    print("\n❌ FAILED: Still getting empty results")
