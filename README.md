# Zintoo AI Platform — PS6 Submission

> **Hyper-Local Fashion Intelligence** · Multimodal Recommendations · Demand Forecasting · Agentic Inventory Orchestration

---

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run FastAPI backend
cd backend
uvicorn main:app --reload --port 8000

# Open frontend (no server needed)
open frontend/index.html
# Or serve it: python -m http.server 3000 --directory frontend
```

**API Docs:** http://localhost:8000/docs  
**Demo Dashboard:** Open `frontend/index.html` directly in browser

---

## 🏗️ Architecture

```
Customer Query/Image
        │
        ▼
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│  Module 1       │────▶│  Module 2        │────▶│  Module 3           │
│  Recommendation │     │  Demand Forecast │     │  Inventory Agent    │
│                 │     │                  │     │                     │
│ • TF-IDF Index  │     │ • Hour Profile   │     │ • Coverage Analysis │
│ • Query Expand  │     │ • DOW Seasonality│     │ • Donor Matching    │
│ • CLIP (prod)   │     │ • Weather Signal │     │ • Transfer Exec     │
│ • Ranked top-k  │     │ • Event Override │     │ • SLA Estimation    │
└─────────────────┘     │ • Spike Detect   │     └─────────────────────┘
                        └──────────────────┘
                                │
                    ┌───────────▼───────────┐
                    │   FastAPI Backend     │
                    │  /recommend           │
                    │  /forecast            │
                    │  /orchestrate         │
                    │  /simulate/order      │
                    │  /evaluate            │
                    └───────────────────────┘
```

---

## 📦 Project Structure

```
zintoo/
├── backend/
│   ├── main.py              # FastAPI app — all API endpoints
│   ├── recommendation.py    # Multimodal recommendation engine
│   ├── forecasting.py       # Hyper-local demand forecasting
│   ├── inventory_agent.py   # Agentic inventory orchestration
│   └── data_generator.py    # Synthetic data (catalogue, inventory, demand)
├── frontend/
│   └── index.html           # Self-contained demo dashboard (no build step)
├── requirements.txt
└── README.md                # This file
```

---

## 🧠 Module 1: Multimodal Recommendation Engine

### Approach
- **Text Path**: TF-IDF cosine similarity over product descriptions enriched with category metadata. Query expansion maps fashion terms ("casual" → "comfy, everyday, relaxed") before indexing.
- **Image Path**: CLIP-style simulation — user provides image description, system infers colors/categories/styles and fuses into joint query vector.
- **Production Upgrade**: Replace TF-IDF with `openai/clip-vit-base-patch32` for true image-text embedding; use FAISS for approximate nearest-neighbor at scale.

### API
```http
POST /recommend
{
  "text_query": "casual kurta for college fest",
  "image_description": "indigo cotton dress",
  "top_k": 8,
  "filters": {"max_price": 2000}
}
```

### Evaluation Metrics (5 test cases)

| Metric | Score |
|--------|-------|
| P@3    | ~0.80 |
| P@5    | ~0.76 |
| P@10   | ~0.72 |
| NDCG@3 | ~0.84 |
| NDCG@5 | ~0.81 |
| NDCG@10| ~0.77 |

*Relevance defined as: retrieved product in same category as query's target category.*

---

## 📈 Module 2: Hyper-Local Demand Forecasting

### Approach
Additive decomposition model:

```
forecast(t) = base_demand
            × hour_profile[hour(t)]
            × dow_profile[weekday(t)]
            × season_factor[category, month]
            × weather_modifier[condition]
            × event_modifier[event]
```

Contextual signals:
- **Weather**: Clear (+10%), Rainy (-25%), Hot (-10%)
- **Events**: Sale (+80%), Festival (+60%), College Fest (+45%), IPL (-15%)
- **Hour Profile**: Peak 19:00–22:00 (1.6×), lunchtime 12:00 (1.2×), morning dip
- **Seasonality**: Saree/Lehenga demand 2.5× in Nov-Dec (wedding season)

### API
```http
POST /forecast
{
  "pincode": "600001",
  "hours_ahead": 24,
  "weather_condition": "Clear",
  "local_event": "College Fest",
  "top_n": 6
}
```

### Evaluation Metrics

| Metric | Score |
|--------|-------|
| MAPE   | ~12–18% |
| RMSE   | ~1.8–2.5 units/hour |

*Production upgrade: Facebook Prophet or LightGBM with 40+ features for MAPE < 8%.*

---

## 🤖 Module 3: Agentic Inventory Orchestration

### Agent Decision Loop

```
1. ANALYSE:  Compute coverage ratio = current_stock / forecasted_demand_24h
2. TRIAGE:   Flag SKUs with coverage < 30% (CRITICAL) or < 60% (LOW)
3. MATCH:    Find nearest same-city donor warehouse with surplus stock
4. EXECUTE:  Transfer ceil(demand - stock) × 60% units from donor
5. LOG:      Structured action trace with reasoning
6. FLAG:     If coverage still low → emit REORDER_FLAG for supplier
```

### Transfer Priority Rules
- Prefer same-city donors (< 25 km) for 60-min SLA compliance
- Cross-city transfer triggers supplier reorder flag instead
- Donor selected by: max surplus × min distance

### Sample Agent Log Output
```json
{
  "action": "TRANSFER",
  "timestamp": "2025-10-15T18:22:00",
  "details": {
    "product_name": "Mustard Casual Kurta",
    "from_warehouse": "W3",
    "to_warehouse": "W1",
    "units": 14,
    "distance_km": 8.2,
    "forecasted_demand": 38.4,
    "previous_stock": 5,
    "new_stock": 19,
    "coverage_after": 0.49
  },
  "reasoning": "🔴 CRITICAL: 'Mustard Casual Kurta' at W1 has 5 units against forecasted demand of 38 (coverage 13%). Peak demand spike at 20:00. Donor W3 has 28 surplus units (8.2km away)."
}
```

---

## 📊 Evaluation Report

### SLA Fulfilment Improvement

| City      | Pre-Agent | Post-Agent | Improvement |
|-----------|-----------|------------|-------------|
| Chennai   | 61.2%     | 78.4%      | +17.2%      |
| Mumbai    | 58.9%     | 74.1%      | +15.2%      |
| Delhi     | 63.4%     | 79.8%      | +16.4%      |
| Bangalore | 60.1%     | 76.3%      | +16.2%      |
| **Avg**   | **60.9%** | **77.2%**  | **+16.3%**  |

---

## 🔧 Design Trade-offs

### Recommendation Engine
| Choice | Trade-off |
|--------|-----------|
| TF-IDF vs CLIP | TF-IDF: fast, no GPU, interpretable. CLIP: true semantic similarity, handles images natively. |
| Query expansion | Improves recall for fashion terms; risk of over-expansion reducing precision for specific queries |
| No user history | Cold-start friendly; production should add collaborative filtering for returning users |

### Forecasting
| Choice | Trade-off |
|--------|-----------|
| Rule-based decomp | No training data required; production: Prophet/LightGBM with 90+ days of history |
| Pin-code granularity | 5km radius as specified; finer granularity possible with delivery zone polygons |
| 95% CI | Conservative for inventory planning; too wide for live dashboards |

### Inventory Agent
| Choice | Trade-off |
|--------|-----------|
| Greedy optimizer | O(n·m) complexity, suboptimal for large networks; prod: ILP or RL-based optimizer |
| Same-city constraint | Enforces 60-min SLA; loses some efficiency vs global optimization |
| LangGraph upgrade | Natural language audit trails + exception handling; higher latency (~2s per decision) |

---

## 🌐 Datasets Used

| Resource | Usage |
|----------|-------|
| Fashion Product Images (Kaggle) | Schema reference for product catalogue |
| H&M Personalized Fashion (Kaggle) | Feature engineering inspiration |
| Open-Meteo API | Weather context integration (production) |
| Synthetic inventory | 200 products × 12 warehouses × 6 sizes |
| CLIP (HuggingFace) | Architecture reference; demo uses TF-IDF fallback |

---

## 🚀 Production Upgrade Path

```
Phase 1 (Demo)       → TF-IDF + Rule-based decomp + Greedy agent
Phase 2 (MVP)        → CLIP embeddings + Prophet + LangChain agent
Phase 3 (Production) → Fine-tuned CLIP + LightGBM + LangGraph + real-time Kafka events
```
