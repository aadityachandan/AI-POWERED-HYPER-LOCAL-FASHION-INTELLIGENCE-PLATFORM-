"""
Zintoo Synthetic Data Generator
Generates: fashion catalogue, micro-warehouse inventory, historical demand
"""
import pandas as pd
import random
import json
import math
from datetime import datetime, timedelta
import hashlib

random.seed(42)
styles_df = pd.read_csv("data/styles.csv", on_bad_lines='skip')

# ── Fashion Catalogue ────────────────────────────────────────────────────────

CATEGORIES = {
    "Kurta": {
        "styles": ["Casual", "Festive", "Formal", "Embroidered", "Printed", "Solid", "Anarkali"],
        "fabrics": ["Cotton", "Silk", "Linen", "Rayon", "Chanderi", "Georgette"],
        "occasions": ["College Fest", "Casual Outing", "Office", "Wedding", "Festival", "Party"],
        "colors": ["Indigo", "Mustard", "Sage Green", "Rose Pink", "Cobalt", "Ivory", "Terracotta", "Lavender"],
        "tags": ["ethnic", "indian wear", "traditional", "fusion", "desi chic"],
    },
    "T-Shirt": {
        "styles": ["Oversized", "Fitted", "Graphic", "Striped", "Polo", "V-Neck", "Crop"],
        "fabrics": ["Cotton", "Jersey", "Pique", "Bamboo", "Modal"],
        "occasions": ["Casual", "Gym", "College", "Street Style", "Travel"],
        "colors": ["White", "Black", "Slate Grey", "Olive", "Navy", "Coral", "Rust"],
        "tags": ["casual", "streetwear", "basics", "everyday", "comfy"],
    },
    "Dress": {
        "styles": ["Wrap", "Shift", "Maxi", "Midi", "Mini", "A-Line", "Bodycon", "Floral"],
        "fabrics": ["Cotton", "Chiffon", "Crepe", "Satin", "Linen", "Georgette"],
        "occasions": ["Date Night", "Brunch", "Beach", "Wedding Guest", "Office"],
        "colors": ["Blush", "Emerald", "Cobalt", "Cream", "Burnt Orange", "Black", "Lilac"],
        "tags": ["feminine", "chic", "elegant", "summer", "western"],
    },
    "Jeans": {
        "styles": ["Slim Fit", "Straight", "Bootcut", "Wide Leg", "Skinny", "Mom", "Boyfriend"],
        "fabrics": ["Denim", "Stretch Denim", "Raw Denim"],
        "occasions": ["Casual", "College", "Night Out", "Travel"],
        "colors": ["Light Wash", "Mid Wash", "Dark Wash", "Black", "White", "Ripped Blue"],
        "tags": ["denim", "bottoms", "casual", "everyday", "versatile"],
    },
    "Saree": {
        "styles": ["Banarasi", "Kanjeevaram", "Chiffon", "Cotton", "Georgette", "Silk", "Printed"],
        "fabrics": ["Silk", "Cotton", "Georgette", "Chiffon", "Net"],
        "occasions": ["Wedding", "Festival", "Office", "Puja", "Reception"],
        "colors": ["Deep Red", "Gold", "Peacock Blue", "Purple", "Beige", "Maroon", "Pink"],
        "tags": ["ethnic", "traditional", "festive", "six-yards", "indian"],
    },
    "Blazer": {
        "styles": ["Structured", "Unstructured", "Cropped", "Double Breasted", "Oversized"],
        "fabrics": ["Wool Blend", "Linen", "Cotton", "Velvet", "Tweed"],
        "occasions": ["Office", "Formal Event", "Smart Casual", "College"],
        "colors": ["Black", "Navy", "Charcoal", "Beige", "Olive", "Burgundy", "Camel"],
        "tags": ["formal", "smart", "power dressing", "work wear", "structured"],
    },
    "Co-ord Set": {
        "styles": ["Printed", "Solid", "Tie-Dye", "Striped", "Floral", "Abstract"],
        "fabrics": ["Cotton", "Rayon", "Linen", "Satin"],
        "occasions": ["Brunch", "Vacation", "Festival", "College", "Party"],
        "colors": ["Sunset Orange", "Teal", "Dusty Rose", "Lime", "Cobalt", "White"],
        "tags": ["matching set", "trendy", "instagram", "effortless", "vacation"],
    },
    "Lehenga": {
        "styles": ["Embroidered", "Printed", "Mirror Work", "Bandhani", "Sequined"],
        "fabrics": ["Silk", "Net", "Georgette", "Velvet", "Cotton"],
        "occasions": ["Wedding", "Sangeet", "Festival", "Engagement"],
        "colors": ["Fuchsia", "Royal Blue", "Emerald", "Peach", "Crimson", "Turquoise"],
        "tags": ["bridal", "festive", "ethnic", "heavy embroidery", "occasion wear"],
    },
}

SIZES = ["XS", "S", "M", "L", "XL", "XXL"]
GENDERS = ["Women", "Men", "Unisex"]
BRANDS = ["ZintooBasics", "UrbanWeave", "DesiLux", "StreetSutra", "EthnicEra", "FusionFolk", "ModernMoksha"]

PRICE_RANGES = {
    "Kurta": (499, 3499),
    "T-Shirt": (299, 1999),
    "Dress": (799, 5999),
    "Jeans": (999, 4999),
    "Saree": (1499, 24999),
    "Blazer": (1999, 12999),
    "Co-ord Set": (999, 5999),
    "Lehenga": (2999, 39999),
}

PINCODES = [
    "600001", "600002", "600003", "600004", "600005",  # Chennai zones
    "600006", "600007", "600008", "600009", "600010",
    "400001", "400002", "400003",  # Mumbai
    "110001", "110002", "110003",  # Delhi
    "560001", "560002",  # Bangalore
]

WAREHOUSE_IDS = [f"W{i}" for i in range(1, 13)]

WAREHOUSE_PINCODE_MAP = {
    "W1": "600001", "W2": "600003", "W3": "600005", "W4": "600007",
    "W5": "600009", "W6": "400001", "W7": "400002", "W8": "400003",
    "W9": "110001", "W10": "110002", "W11": "560001", "W12": "560002",
}


def _sku_from_product_id(product_id: str, size: str) -> str:
    h = hashlib.md5(f"{product_id}-{size}".encode()).hexdigest()[:6].upper()
    return f"SKU-{h}"


def generate_catalogue(n: int = 200) -> list[dict]:
    catalogue = []
    for i in range(1, n + 1):
        category = random.choice(list(CATEGORIES.keys()))
        meta = CATEGORIES[category]
        style = random.choice(meta["styles"])
        fabric = random.choice(meta["fabrics"])
        color = random.choice(meta["colors"])
        occasion = random.choice(meta["occasions"])
        brand = random.choice(BRANDS)
        gender = "Women" if category in ["Saree", "Lehenga"] else random.choice(GENDERS)
        lo, hi = PRICE_RANGES[category]
        price = round(random.uniform(lo, hi), -1)
        rating = round(random.uniform(3.5, 5.0), 1)
        reviews = random.randint(12, 1850)
        tags = random.sample(meta["tags"], min(3, len(meta["tags"])))
        name = f"{color} {style} {category}"
        description = (
            f"A {fabric.lower()} {style.lower()} {category.lower()} in {color.lower()} — "
            f"perfect for {occasion.lower()}. Crafted by {brand}, this piece blends style and comfort. "
            f"Ideal for {', '.join(tags[:2])} looks."
        )
        product_id = f"PROD-{i:04d}"
        catalogue.append({
            "product_id": product_id,
            "name": name,
            "brand": brand,
            "category": category,
            "style": style,
            "fabric": fabric,
            "color": color,
            "occasion": occasion,
            "gender": gender,
            "price": price,
            "sizes_available": random.sample(SIZES, random.randint(3, 6)),
            "tags": tags,
            "description": description,
            "rating": rating,
            "reviews": reviews,
            "image_url": f"https://picsum.photos/seed/{product_id}/300/400",
        })
    return catalogue


def generate_inventory(catalogue: list[dict]) -> list[dict]:
    inventory = []
    for product in catalogue:
        wh_ids = random.sample(WAREHOUSE_IDS, random.randint(2, 5))
        for wh_id in wh_ids:
            for size in product["sizes_available"]:
                stock = random.randint(0, 80)
                inventory.append({
                    "product_id": product["product_id"],
                    "sku": _sku_from_product_id(product["product_id"], size),
                    "warehouse_id": wh_id,
                    "pincode": WAREHOUSE_PINCODE_MAP[wh_id],
                    "size": size,
                    "current_stock": stock,
                    "reorder_threshold": random.randint(5, 20),
                    "max_capacity": 100,
                    "last_updated": datetime.now().isoformat(),
                })
    return inventory


def generate_historical_demand(
    catalogue: list[dict],
    days: int = 30
) -> list[dict]:
    """Generate synthetic hourly demand per product per pincode."""
    records = []
    base_time = datetime.now() - timedelta(days=days)

    # Sample 40 products for demand records
    sampled = random.sample(catalogue, min(40, len(catalogue)))

    for product in sampled:
        pincode = random.choice(PINCODES)
        base_demand = random.randint(1, 12)

        for day_offset in range(days):
            for hour in range(6, 23):  # 6AM to 10PM
                dt = base_time + timedelta(days=day_offset, hours=hour)
                dow = dt.weekday()  # 0=Monday, 6=Sunday

                # Seasonal patterns
                hour_factor = 1.0
                if 10 <= hour <= 13:
                    hour_factor = 1.4  # lunch browse spike
                elif 19 <= hour <= 22:
                    hour_factor = 1.8  # evening prime
                elif hour < 9:
                    hour_factor = 0.4

                weekend_factor = 1.5 if dow >= 5 else 1.0

                # Category-specific patterns
                cat_factor = 1.2 if product["category"] in ["Kurta", "Saree", "Lehenga"] and dow >= 5 else 1.0

                expected = base_demand * hour_factor * weekend_factor * cat_factor
                noise = random.gauss(0, expected * 0.2)
                demand = max(0, round(expected + noise))

                records.append({
                    "timestamp": dt.isoformat(),
                    "product_id": product["product_id"],
                    "sku": _sku_from_product_id(product["product_id"], "M"),
                    "pincode": pincode,
                    "demand": demand,
                    "day_of_week": dow,
                    "hour": hour,
                    "is_weekend": dow >= 5,
                    "weather_temp": round(random.uniform(22, 38), 1),
                    "weather_condition": random.choice(["Clear", "Cloudy", "Rainy", "Hot"]),
                    "local_event": random.choice([None, None, None, "College Fest", "Sale", "Festival", "IPL Match"]),
                })
    return records


def get_all_data():
    catalogue = generate_catalogue(200)
    inventory = generate_inventory(catalogue)
    demand_history = generate_historical_demand(catalogue, days=30)
    return catalogue, inventory, demand_history


if __name__ == "__main__":
    c, inv, dem = get_all_data()

    inventory_df = pd.DataFrame(inv)
    inventory_df.to_csv("data/inventory.csv", index=False)
    inventory = []

    for _, row in styles_df.iterrows():
        product_id = str(row["id"])   # ✅ MATCH WITH RECOMMENDER

        wh_ids = random.sample(WAREHOUSE_IDS, random.randint(2, 4))

        for wh_id in wh_ids:
            inventory.append({
                "product_id": product_id,
                "sku": f"SKU-{product_id}",
                "warehouse_id": wh_id,
                "pincode": WAREHOUSE_PINCODE_MAP[wh_id],
                "current_stock": random.randint(0, 20),
                "reorder_threshold": random.randint(2, 5)
            })

    inventory_df = pd.DataFrame(inventory)
    inventory_df.to_csv("data/inventory.csv", index=False)

    print("✅ Inventory rebuilt from styles.csv")
    print(f"Catalogue: {len(c)} products")
    print(f"Inventory: {len(inv)} SKU-warehouse records")
    print(f"Demand history: {len(dem)} records")
    print("\nSample product:")
    print(json.dumps(c[0], indent=2))

    

    print("✅ Inventory saved")