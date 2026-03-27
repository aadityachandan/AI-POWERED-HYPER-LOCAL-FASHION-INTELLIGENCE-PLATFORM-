#!/usr/bin/env python3
"""Test fallback scoring for "No results" queries"""

import pandas as pd
from recommendation import get_recommendations

# Load the dataset
print("📂 Loading styles.csv...")
df = pd.read_csv('styles.csv', on_bad_lines='skip', engine='python')
print(f"✅ Loaded {len(df)} products\n")

# Test queries including ones with stop words and complex queries
test_queries = [
    "kurta",                                    # Simple - should have strict matches
    "men casual kurta",                         # Multiple words - strict matches
    "men casual kurta for college fest",       # With stop words - tests fallback
    "women dress with embroidery",              # With stop words
    "formal shirt in black color",              # With stop words
    "grey tshirt for men",                      # Rearranged with stop words
    "shoes and sandals",                        # Multiple items with and
]

print("=" * 80)
print("FALLBACK SCORING TEST (Stop Words + Partial Matches)")
print("=" * 80)

for query in test_queries:
    print(f"\n🔍 Query: '{query}'")
    
    try:
        response = get_recommendations(df, query, top_k=3)
        results = response['results']
        
        if len(results) == 0:
            print(f"   ❌ No results")
        else:
            print(f"   ✅ Found {len(results)} results:")
            for i, result in enumerate(results, 1):
                print(f"     {i}. {result['productDisplayName'][:50]} | Type: {result['articleType']} | Score: {result['score']:.2f}")
    except Exception as e:
        print(f"   ❌ Error: {e}")

print("\n" + "=" * 80)
print("✅ Fallback scoring test complete!")
print("=" * 80)
