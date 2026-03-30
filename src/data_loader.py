import pandas as pd

def load_fashion_products_data():
    """Load styles.csv dataset for product recommendations."""
    try:
        df = pd.read_csv("data/styles.csv", on_bad_lines='skip')
        df = df.dropna(subset=["id", "productDisplayName"])
        
        print("✅ Loaded products:", len(df))
        
        return df   # ✅ FIXED (REMOVED .head(500))

    except FileNotFoundError:
        print("❌ styles.csv not found")
        return None

    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None