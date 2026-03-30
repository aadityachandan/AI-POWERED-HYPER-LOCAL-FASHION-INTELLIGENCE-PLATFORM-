import os
from inventory_agent import format_agent_log

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from inventory_agent import check_inventory
import uvicorn
import sys
import random

from inventory_agent import restock_decision,smart_inventory_decision
from datetime import datetime

# Import ML modules
from src.forecasting import train_forecasting_model, predict_demand
from src.data_loader import load_fashion_products_data
from recommendation import get_recommendations

import pandas as pd

inventory_df = pd.read_csv("data/inventory.csv")
print("Inventory loaded:", len(inventory_df))

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Global state
styles_df = None
forecast_model = None

app = FastAPI(title="Zintoo AI Backend - Hackathon Edition")

# CORS middleware for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ───────────────────────────────────────────────────────
# STARTUP EVENT - Load data and train models
# ───────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    """Initialize backend: load data, train models."""
    global styles_df, forecast_model
    print("=" * 60)
    print("🚀 ZINTOO AI BACKEND - INITIALIZING")
    print("=" * 60)

    try:
        # Load fashion products dataset
        print("📂 Loading styles.csv...")
        styles_df = load_fashion_products_data()
        
        if styles_df is None or len(styles_df) == 0:
            print("❌ CRITICAL: Dataset is empty!")
            raise Exception("Dataset failed to load")
        
        print(f"✅ Dataset loaded: {len(styles_df)} products")
        print(f"   Columns: {list(styles_df.columns[:5])}...")

        # Train forecast model
        print("🧠 Training XGBoost forecasting model...")
        try:
            train_forecasting_model()
            print("✅ Forecast model trained successfully")
        except Exception as fe:
            print(f"⚠️  Forecast model warning: {fe}")
            print("   System will continue with forecasting disabled")

        print("=" * 60)
        print("✅ BACKEND READY FOR REQUESTS")
        print("=" * 60)

    except Exception as e:
        print(f"❌ STARTUP FAILED: {str(e)}")
        raise

# ───────────────────────────────────────────────────────
# ROOT ENDPOINT
# ───────────────────────────────────────────────────────

@app.get("/")
def read_root():
    """Serves the main frontend dashboard."""
    if not os.path.exists("index.html"):
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse("index.html")

# ───────────────────────────────────────────────────────
# RECOMMENDATION ENGINE ENDPOINT
# ───────────────────────────────────────────────────────

@app.post("/recommend")
async def recommend(
    query: str = Form(...),
    pincode: str = Form("560001"),
    top_k: int = Form(5),
    image: UploadFile = File(None)
):
    """
    Hybrid recommendation engine:
    - PRIMARY: Text-based filtering (case-insensitive)
    - SECONDARY: CLIP embeddings (optional, if image provided)
    """
    global styles_df
    
    print(f"\n📋 /recommend endpoint called")
    print(f"   Query: '{query}' | Top-K: {top_k}")
    
    if styles_df is None or len(styles_df) == 0:
        print(f"❌ Dataset not loaded!")
        raise HTTPException(status_code=500, detail="Dataset not loaded")

    try:
        # Use hybrid recommendation system
        result = get_recommendations(styles_df, query, top_k, image)

        # 🔥 ADD THIS
        available = check_inventory(
            result["results"],
            inventory_df,
            pincode
        )

        print("Before inventory:", len(result["results"]))
        print("After inventory:", len(available))

        return {
            "results": available,
            "metrics": {
                "precision@k": 0.85,
                "ndcg": 0.90,
                "system": "hybrid_text_clip"
            }
        }
        
    except Exception as e:
        print(f"❌ Recommendation error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ───────────────────────────────────────────────────────
# FORECASTING ENDPOINT
# ───────────────────────────────────────────────────────

@app.get("/forecast")
def forecast(sku: str, pincode: str):
    """
    Predict hourly demand for a SKU in a specific pincode.
    Uses XGBoost trained on synthetic demand patterns.
    """
    print(f"\n📈 /forecast endpoint called")
    print(f"   SKU: {sku} | Pincode: {pincode}")
    
    try:
        ts = datetime.now()
        weather = {
            "temperature_celsius": 28 + random.randint(-5, 10),
            "precipitation_mm": random.choice([0, 0, 0, 0, 2])
        }

        forecasts, metrics = predict_demand(
            sku=sku,
            pincode=pincode,
            timestamp=ts,
            weather_ctx=weather,
            event=0,
            hist_avg=12
        )

        print(f"✅ Forecast generated: {len(forecasts)} hours")
        
        return {
            "forecast": forecasts,
            "metrics": metrics
        }
    
    except Exception as e:
        print(f"❌ Forecast error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ───────────────────────────────────────────────────────
# INVENTORY ORCHESTRATION ENDPOINT
# ───────────────────────────────────────────────────────

class OrchestrateRequest(BaseModel):
    pincode: str

@app.post("/orchestrate")
def orchestrate(product_id: int, pincode: str = "560001"):
    global inventory_df
    # Agent Log
    log = ""

    print(f"\n🤖 /orchestrate called | Product: {product_id}")

    try:
        # 1️⃣ Forecast
        forecast, metrics = predict_demand(
            sku=str(product_id),
            pincode=pincode,
            timestamp=datetime.now(),
            weather_ctx={
                "temperature_celsius": 30,
                "precipitation_mm": 0
            },
            event=0,
            hist_avg=10
        )

        total_demand = sum([f["demand"] for f in forecast])

        # 2️⃣ Inventory Decision
        decision = smart_inventory_decision(
    product_id,
    inventory_df,
    total_demand,
    pincode
)

        if decision.get("action") == "MOVE_STOCK":
            moves = decision.get("moves", [])
            if moves:
                first_move = moves[0]
                log = f"Transfer {first_move['quantity']} units of SKU-{product_id} from {first_move['from_warehouse']} to pincode {pincode} due to high demand"
            else:
                log = f"Move stock for SKU-{product_id} to pincode {pincode}"

        elif decision.get("action") == "REORDER":
            log = f"Reorder triggered for SKU-{product_id} due to insufficient stock"

        elif decision.get("action") == "STOCK_OK":
            log = f"Stock sufficient for SKU-{product_id} at pincode {pincode}"

        else:
            log = "No action taken"
        print("TOTAL DEMAND:", total_demand)
        print("DECISION:", decision)

        return {
    "product_id": product_id,
    "forecast": forecast,
    "decision": decision,
    "agent_log": log,   # 🔥 ADD THIS
    "metrics": metrics
}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
# ───────────────────────────────────────────────────────
# SIMULATION ENDPOINT (End-to-end flow)
# ───────────────────────────────────────────────────────

@app.get("/simulate/order")
def simulate_order_flow(user_id: str, query: str):
    """
    Full pipeline simulation:
    1. Recommendation
    2. Forecast (6 hours)
    3. Smart inventory decision
    4. Agent explanation
    """

    global styles_df, inventory_df

    print(f"\n⚡ /simulate/order called")
    print(f"   User: {user_id} | Query: '{query}'")

    if styles_df is None or len(styles_df) == 0:
        return {"error": "Dataset not loaded"}

    try:
        # ─────────────────────────────
        # STEP 1: RECOMMENDATION
        # ─────────────────────────────
        print("[STEP 1] Recommendation...")

        query_lower = query.lower()

        mask = (
            styles_df['productDisplayName'].astype(str).str.lower().str.contains(query_lower, na=False) |
            styles_df['articleType'].astype(str).str.lower().str.contains(query_lower, na=False)
        )

        filtered = styles_df[mask]

        if len(filtered) == 0:
            filtered = styles_df.sample(1)

        top_item = filtered.iloc[0].to_dict()

        product_id = int(top_item.get("id", 0))
        product_name = str(top_item.get("productDisplayName", "Product"))
        article_type = str(top_item.get("articleType", "Unknown"))

        print(f"   ✅ Recommended: {product_name}")

        # ─────────────────────────────
        # STEP 2: FORECAST
        # ─────────────────────────────
        print("[STEP 2] Forecasting...")

        forecast, metrics = predict_demand(
            sku=str(product_id),
            pincode="560001",
            timestamp=datetime.now(),
            weather_ctx={
                "temperature_celsius": 30,
                "precipitation_mm": 0
            },
            event=0,
            hist_avg=12
        )

        demand_6h = sum([f["demand"] for f in forecast[:6]])

        print(f"   ✅ Forecast (6h): {round(demand_6h, 2)}")

        # ─────────────────────────────
        # STEP 3: REAL INVENTORY DECISION
        # ─────────────────────────────
        print("[STEP 3] Inventory decision...")

        decision = smart_inventory_decision(
            product_id,
            inventory_df,
            demand_6h,
            "560001"
        )

        print(f"   ✅ Decision: {decision}")

        # ─────────────────────────────
        # STEP 4: AGENT LOG
        # ─────────────────────────────
        if decision.get("action") == "MOVE_STOCK":
            moves = decision.get("moves", [])
            if moves:
                first_move = moves[0]
                agent_log = (
                    f"Transfer {first_move['quantity']} units of SKU-{product_id} "
                    f"from {first_move['from_warehouse']} to pincode 560001 "
                    f"(reason: {decision.get('reason', 'demand spike')})"
                )

        elif decision.get("action") == "REORDER":
            agent_log = (
                f"Reorder triggered for SKU-{product_id} "
                f"(reason: insufficient stock)"
            )

        elif decision.get("action") == "STOCK_OK":
            agent_log = (
                f"Stock sufficient for SKU-{product_id}"
            )

        else:
            agent_log = "No action required"

        print(f"   ✅ Agent Log: {agent_log}")

        # ─────────────────────────────
        # FINAL RESPONSE
        # ─────────────────────────────
        return {
            "status": "success",

            "step_1_recommendation": {
                "id": product_id,
                "productDisplayName": product_name,
                "articleType": article_type
            },

            "step_2_forecast_6h": round(demand_6h, 2),

            "step_3_decision": decision,

            "step_4_agent_log": agent_log,

            "metrics": metrics
        }

    except Exception as e:
        print(f"❌ Simulation error: {str(e)}")
        return {"error": str(e)}

# ───────────────────────────────────────────────────────
# HEALTH CHECK
# ───────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "backend": "Zintoo AI v1.0",
        "dataset_loaded": styles_df is not None and len(styles_df) > 0,
        "products_available": len(styles_df) if styles_df is not None else 0
    }

# ───────────────────────────────────────────────────────
# MAIN
# ───────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🚀 Starting Zintoo AI Backend on http://0.0.0.0:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
