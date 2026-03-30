# recommendation.py - Hybrid Recommendation System (Text + CLIP)

import pandas as pd
from typing import Optional, List
import io
import pandas as pd
# 🔥 Load image mapping once
image_df = pd.read_csv("data/images.csv")
image_map = dict(zip(image_df["filename"], image_df["link"]))
# Category mapping for strict detection
CATEGORY_MAP = {
    # 👕 Shirts / Tops
    "shirt": "shirts", "shirts": "shirts",
    "formal shirt": "shirts", "office shirt": "shirts",
    "casual shirt": "shirts",
    "button down": "shirts",
    
    "tshirt": "tshirts", "tshirts": "tshirts",
    "t-shirt": "tshirts", "tee": "tshirts",
    "graphic tee": "tshirts", "round neck": "tshirts",
    "polo": "tshirts", "polo t shirt": "tshirts",

    "top": "tops", "tops": "tops",
    "crop top": "tops", "tank top": "tops",
    "camisole": "tops", "camis": "tops",

    # 👖 Bottomwear
    "jean": "jeans", "jeans": "jeans",
    "denim": "jeans",
    
    "pant": "trousers", "pants": "trousers",
    "trouser": "trousers", "trousers": "trousers",
    "formal pants": "trousers",

    "cargo": "trousers", "cargo pants": "trousers",

    "short": "shorts", "shorts": "shorts",
    "gym shorts": "shorts",

    "track pant": "track pants", "track pants": "track pants",
    "jogger": "track pants", "joggers": "track pants",
    "sweatpant": "track pants",

    "legging": "leggings", "leggings": "leggings",
    "yoga pants": "leggings",

    # 👗 Dresses
    "dress": "dresses", "dresses": "dresses",
    "gown": "dresses", "maxi": "dresses",
    "mini dress": "dresses", "party dress": "dresses",
    "one piece": "dresses",

    # 🧥 Outerwear
    "hoodie": "sweatshirts", "hoodies": "sweatshirts",
    "sweatshirt": "sweatshirts", "sweatshirts": "sweatshirts",
    "zip hoodie": "sweatshirts",

    "jacket": "jackets", "jackets": "jackets",
    "coat": "jackets", "winter jacket": "jackets",
    "bomber jacket": "jackets",

    "blazer": "blazers", "blazers": "blazers",
    "suit jacket": "blazers",

    "sweater": "sweaters", "pullover": "sweaters",

    # 👘 Ethnic (VERY IMPORTANT in India)
    "kurta": "kurtas", "kurtas": "kurtas",
    "kurti": "kurtis", "kurtis": "kurtis",
    "ethnic top": "kurtis",

    "kurta set": "kurta sets", "kurta sets": "kurta sets",
    "ethnic set": "kurta sets",

    "saree": "sarees", "sarees": "sarees",
    "sari": "sarees", "silk saree": "sarees",
    "wedding saree": "sarees",

    "lehenga": "lehenga choli",
    "lehenga choli": "lehenga choli",
    "bridal lehenga": "lehenga choli",

    "dupatta": "dupatta", "chunni": "dupatta",

    # 👟 Footwear
    "shoe": "shoes", "shoes": "shoes",
    "sneaker": "casual shoes", "sneakers": "casual shoes",
    "running shoe": "sports shoes",
    "gym shoe": "sports shoes",
    "trainer": "sports shoes",

    "formal shoe": "formal shoes",
    "office shoes": "formal shoes",

    "loafer": "casual shoes", "loafers": "casual shoes",

    "sandal": "sandals", "sandals": "sandals",
    "chappal": "sandals",  # Indian keyword

    "heel": "heels", "heels": "heels",
    "high heel": "heels",

    "flat": "flats", "flats": "flats",
    "ballet": "flats",

    "flip flop": "flip flops",
    "slipper": "flip flops",

    # 🎒 Bags
    "bag": "bags",
    "handbag": "handbags", "purse": "handbags",
    "ladies bag": "handbags",

    "backpack": "backpacks", "school bag": "backpacks",
    "college bag": "backpacks",

    "laptop bag": "laptop bag",
    "office bag": "laptop bag",

    # ⌚ Accessories
    "watch": "watches", "watches": "watches",
    "smartwatch": "watches",

    "belt": "belts", "belts": "belts",

    "wallet": "wallets", "wallet": "wallets",

    "sunglass": "sunglasses", "goggles": "sunglasses",

    "cap": "caps", "hat": "caps",

    # 💄 Beauty (high search volume)
    "lipstick": "lipstick",
    "lip balm": "lip care",
    "lip gloss": "lip gloss",

    "kajal": "kajal and eyeliner",
    "eyeliner": "kajal and eyeliner",

    "foundation": "foundation and primer",
    "bb cream": "foundation and primer",

    "perfume": "perfume and body mist",
    "body spray": "perfume and body mist",

    "deodorant": "deodorant",
}

def get_recommendations(
    df: pd.DataFrame,
    query: str,
    top_k: int = 5,
    image = None
):
    ALL_CATEGORIES = set(df["articleType"].dropna().str.lower().unique())
    """
    Hybrid recommendation system:
    - PRIMARY: Text-based filtering (pandas, case-insensitive word matching)
    - SECONDARY: CLIP image embeddings (optional, fallback if no image)
    
    Args:
     
           df: Pandas DataFrame with fashion products
        query: Natural language search query
        top_k: Number of results to return
        image: Optional uploaded image file
    
    Returns:
        dict with "results" list in API format
    """
    
    print(f"\n📋 RECOMMENDATION SYSTEM")
    print(f"   Query: '{query}'")
    print(f"   Top-K: {top_k}")
    print(f"   Image provided: {image is not None}")
    
    if df is None or len(df) == 0:
        print("❌ DataFrame is empty!")
        return {"results": []}
    
    # ─ STEP 0: CLEAN DATA & PREPARE SEARCH TEXT ─
    df = df.copy()
    
    # Convert all relevant columns to lowercase
    df["articleType"] = df["articleType"].astype(str).str.lower()
    df["productDisplayName"] = df["productDisplayName"].astype(str).str.lower()
    if "gender" in df.columns:
        df["gender"] = df["gender"].astype(str).str.lower()
    if "subCategory" in df.columns:
        df["subCategory"] = df["subCategory"].astype(str).str.lower()
    if "usage" in df.columns:
        df["usage"] = df["usage"].astype(str).str.lower()
    
    # Create combined search text from all relevant columns (space-separated)
    search_parts = []
    if "productDisplayName" in df.columns:
        search_parts.append(df["productDisplayName"].astype(str))
    if "articleType" in df.columns:
        search_parts.append(df["articleType"].astype(str))
    if "subCategory" in df.columns:
        search_parts.append(df["subCategory"].astype(str))
    if "usage" in df.columns:
        search_parts.append(df["usage"].astype(str))
    
    # Concatenate search parts with space as separator
    df["search_text"] = pd.concat(search_parts, axis=1).fillna("").agg(" ".join, axis=1)
    
    # ─ STEP 1: TEXT-BASED FILTERING (PRIMARY) ─
    print(f"\n   [TEXT FILTERING] Searching {len(df)} products...")
    results = text_filter_recommendations(df, query, top_k)
    
    # ─ STEP 2: CLIP IMAGE EMBEDDINGS (OPTIONAL) ─
    if image is not None and len(results) > 0:
        print(f"\n   [CLIP EMBEDDINGS] Image provided, enhancing results...")
        try:
            results = enhance_with_clip(results, image, df)
            print(f"   ✅ Results enhanced with CLIP embeddings")
        except Exception as e:
            print(f"   ⚠️  CLIP enhancement failed: {e}")
            print(f"   → Using text-only results")
    
    print(f"\n✅ RETURNING {len(results)} results")
    return {"results": results}


def detect_gender(query: str) -> Optional[str]:
    """
    Detect gender from query words.
    
    Returns:
        "men", "women", "girls", "boys", or None if no gender detected
    """
    query_lower = query.lower()
    query_words = query_lower.split()
    
    # Detect gender keywords
    if "men" in query_words or "mens" in query_words or "male" in query_words:
        return "men"
    elif "women" in query_words or "womens" in query_words or "female" in query_words:
        return "women"
    elif "girls" in query_words or "girl" in query_words:
        return "girls"
    elif "boys" in query_words or "boy" in query_words:
        return "boys"
    
    return None


def extract_intent(query: str, df: pd.DataFrame) -> tuple:
    """
    Extract category and style from query using strict category mapping.
    
    Category detection uses category_map for precise matching:
    - "kurta" → maps to "kurta" datatype
    - "shoe" → maps to "shoes" datatype
    
    Returns:
        (category, style) - both strings or None if not found
    """
    STYLE_KEYWORDS = ["casual", "formal", "sports", "ethnic", "party"]
    
    query_lower = query.lower()
    query_words = query_lower.split()
    
    print(f"WORDS: {query_words}")
    
    # Detect category ONLY using the category_map
    category = None
    for word in query_words:
        if word in CATEGORY_MAP:
            category = CATEGORY_MAP[word]
            break
    
    # Detect style from predefined list
    style = None
    for s in STYLE_KEYWORDS:
        if s in query_words:
            style = s
            break
    
    print(f"DETECTED CATEGORY: {category if category else 'None'}")
    
    return category, style


def calculate_text_score(query_words: set, product_name: str) -> float:
    """
    Calculate text matching score based on query words in product name.
    
    Returns score between 0 and 1.
    """
    if not query_words or not product_name:
        return 0.0
    
    product_lower = product_name.lower()
    matches = sum(1 for word in query_words if word in product_lower)
    
    # Score: (matches / total_words) normalized to [0, 1]
    text_score = matches / len(query_words) if query_words else 0.0
    return min(1.0, text_score)


def calculate_style_score(style: str, usage: str) -> float:
    """
    Calculate style boost score if usage matches style intent.
    
    Returns score between 0 and 1.
    """
    if not style or not usage:
        return 0.0
    
    usage_lower = str(usage).lower()
    style_lower = style.lower()
    
    # Full match or partial match
    if style_lower in usage_lower or usage_lower in style_lower:
        return 1.0
    
    return 0.0


def text_filter_recommendations(
    df: pd.DataFrame,
    query: str,
    top_k: int
) -> List[dict]:
    """
    Myntra-level search with primary/secondary word distinction.
    
    Strategy:
    1. Split words into PRIMARY (categories) and SECONDARY (styles)
    2. STRICT filtering: ALL primary words must be found
    3. Apply gender filter AFTER primary filtering
    4. Score: count of matched primary words + secondary boost
    5. Return items sorted by score (desc)
    
    Example:
    - Query: "men casual kurta for college fest"
      → Primary: ["kurta"]
      → Secondary: ["casual", "college", "fest"]
      → Strict filter: only kurtas
      → Gender filter: only men's products
      → Score boost: +0.5 for casual/college/fest matches
    """
    
    # Stop words to remove
    STOP_WORDS = {"for", "the", "and", "with", "in", "on", "a", "an", "is", "are", "to"}
    
    # Style keywords (secondary words for scoring boost)
    STYLE_KEYWORDS = {"casual", "formal", "sports", "ethnic", "party", "college", "fest"}
    
    print(f"QUERY: {query}")
    
    if not query or query.strip() == "":
        print(f"   → Empty query, returning empty results")
        return []
    
    query_lower = query.lower()
    query_words = query_lower.split()
    print(f"WORDS (raw): {query_words}")
    
    # Detect gender from query
    gender = detect_gender(query)
    print(f"DETECTED GENDER: {gender if gender else 'None'}")
    
    # Remove gender keywords and stop words
    gender_keywords = {"men", "mens", "male", "women", "womens", "female", "boys", "boy", "girls", "girl"}
    cleaned_words = [w for w in query_words if w not in gender_keywords and w not in STOP_WORDS]
    
    # Split into PRIMARY (categories from CATEGORY_MAP) and SECONDARY (styles)
    primary_words = [w for w in cleaned_words if w in CATEGORY_MAP]
    secondary_words = [w for w in cleaned_words if w in STYLE_KEYWORDS]
    
    print(f"PRIMARY WORDS (categories): {primary_words}")
    print(f"SECONDARY WORDS (styles): {secondary_words}")
    
    if not primary_words:
    # Try to infer category from query using search_text
        query_words = query.lower().split()

        mask = pd.Series([False] * len(df))
        for word in query_words:
            word_mask = df['search_text'].str.contains(word, na=False)
            mask = mask | word_mask

        filtered_df = df[mask]

        # If still empty → fallback to full dataset
        if len(filtered_df) == 0:
            filtered_df = df.copy()
    else:
        filtered_df = df.copy()
        for word in primary_words:
            category = CATEGORY_MAP.get(word, word)

            mask = filtered_df['articleType'].str.contains(category, na=False)
            filtered_df = filtered_df[mask]
    
   
    
    print(f"FILTERED COUNT (primary words): {len(filtered_df)}")
    
    if len(filtered_df) == 0:
        print(f"   → No products match primary words")
        return []
    
    # Apply strict gender filter if gender was specified
    if gender and 'gender' in filtered_df.columns:
        gender_filtered_df = filtered_df[filtered_df['gender'].str.strip().str.lower() == gender]
        print(f"FILTERED COUNT (after gender): {len(gender_filtered_df)}")
        
        if len(gender_filtered_df) > 0:
            # Gender filter successful, use gender-filtered results
            filtered_df = gender_filtered_df
        else:
            # Gender filter produced no results, fallback to all matching primary words
            print(f"   → No {gender} products found, falling back to all matching products")
    
    # Score results: count matches from both primary and secondary words
    scored_results = []
    
    for _, row in filtered_df.iterrows():
        product_id = int(row.get('id', 0)) if pd.notna(row.get('id')) else 0
        product_name = str(row.get('productDisplayName', ''))
        article_type = str(row.get('articleType', ''))
        search_text = str(row.get('search_text', ''))
        query_words = set(query.lower().split())

        text_score = calculate_text_score(query_words, search_text)
        
        # Count primary word matches (should match all of them in strict mode)
        primary_matches = sum(1 for word in primary_words if word in search_text)
        
        # Count secondary word matches (for scoring boost)
        secondary_matches = sum(1 for word in secondary_words if word in search_text)
        
        # Score: primary matches + secondary matches as boost (0.5 weight)
        # NO gender penalty - gender filtering is strict/fallback, not scored
        match_score = (
    float(primary_matches) +
    (0.5 * secondary_matches) +
    (0.7 * text_score)
)
        if "hoodie" in query.lower() and "hoodie" in article_type:
            match_score += 1.0
        
        filename = f"{int(product_id)}.jpg"
        image_url = image_map.get(filename, "https://via.placeholder.com/150")

        result_item = {
    "id": product_id,
    "productDisplayName": product_name.strip().title(),
    "articleType": article_type.strip().title(),
    "image_url": image_url,
    "score": match_score
}
        scored_results.append(result_item)
    
    # Sort by score (descending) and return top K
    scored_results.sort(key=lambda x: x['score'], reverse=True)
    results = scored_results[:top_k]
    
    print(f"   → Returning {len(results)} matched products")
    return results


def enhance_with_clip(
    results: List[dict],
    image,
    df: pd.DataFrame
) -> List[dict]:
    """
    Optional CLIP enhancement: rerank results using image embeddings.
    
    This is a FALLBACK strategy:
    - If CLIP is available and image is provided: rerank by visual similarity
    - If CLIP is unavailable: return original results
    - If image is invalid: return original results
    
    Note: CLIP requires model download on first run (may take time)
    """
    
    try:
        # Try to import CLIP (optional dependency)
        try:
            from transformers import CLIPProcessor, CLIPModel
            import torch
            from PIL import Image
        except ImportError:
            print(f"   ⚠️  CLIP not installed, skipping image enhancement")
            return results
        
        # Load CLIP model
        print(f"   → Loading CLIP model...")
        model_name = "openai/clip-vit-base-patch32"
        model = CLIPModel.from_pretrained(model_name)
        processor = CLIPProcessor.from_pretrained(model_name)
        
        # Process uploaded image
        print(f"   → Processing uploaded image...")
        image_data = io.BytesIO(image.file.read())
        image_pil = Image.open(image_data).convert('RGB')
        
        # Get image embedding
        image_inputs = processor(images=image_pil, return_tensors="pt")
        with torch.no_grad():
            image_features = model.get_image_features(**image_inputs)
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        
        # Score results based on visual similarity to product names/types
        print(f"   → Computing visual similarity scores...")
        enhanced_results = []
        
        for result in results:
            # Create text description of product
            description = f"{result['productDisplayName']} {result['articleType']}"
            
            # Get text embedding
            text_inputs = processor(text=description, return_tensors="pt", padding=True)
            with torch.no_grad():
                text_features = model.get_text_features(**text_inputs)
            text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
            
            # Compute similarity
            similarity = (image_features @ text_features.T).item()
            
            # Blend visual and original scores
            original_score = result['score']
            visual_boost = max(0, similarity)  # Clip to [0, inf)
            new_score = 0.7 * original_score + 0.3 * (visual_boost / 2)  # Normalize boost
            
            result['score'] = min(1.0, new_score)  # Cap at 1.0
            enhanced_results.append(result)
        
        # Re-sort by new scores
        enhanced_results.sort(key=lambda x: x['score'], reverse=True)
        
        print(f"   ✅ Visual enhancement complete")
        return enhanced_results
    
    except Exception as e:
        print(f"   ⚠️  CLIP enhancement error: {str(e)}")
        print(f"   → Returning original text-only results")
        return results
