from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
from src.weather_api import get_weather, INDIAN_CITIES
from src.data_loader import load_hm_data, load_fashion_products_data, generate_synthetic_inventory
from src.embeddings import get_text_embedding

class RecommendationState(TypedDict):
    user_id: str
    location: str
    weather_context: Dict[str, Any]
    user_history: List[Dict[str, Any]]
    candidate_products: List[Dict[str, Any]]
    final_recommendations: List[Dict[str, Any]]
    forecast_alerts: List[Dict[str, Any]]

# Global data vars (for local testing/prototyping)
_styles_df = None
_articles_df = None
_transactions_df = None
_inventory_df = None

def init_data():
    global _styles_df, _articles_df, _transactions_df, _inventory_df
    print("Loading datasets...")
    _styles_df = load_fashion_products_data()
    _articles_df, _transactions_df = load_hm_data()
    
    # Generate syntax inventory for a subset of products to keep it fast
    sample_pids = _styles_df['id'].head(100).tolist()
        
    _inventory_df = generate_synthetic_inventory(sample_pids)
    print("Data loaded successfully.")

def fetch_weather_node(state: RecommendationState) -> RecommendationState:
    print(f"--> [Node: fetch_weather_node] Getting weather for {state['location']}")
    coords = INDIAN_CITIES.get(state['location'].lower(), INDIAN_CITIES['mumbai'])
    weather = get_weather(*coords)
    state['weather_context'] = weather
    return state

def fetch_history_node(state: RecommendationState) -> RecommendationState:
    print(f"--> [Node: fetch_history_node] Getting history for user {state['user_id']}")
    global _transactions_df
    
    user_history = []
    if _transactions_df is not None and not _transactions_df.empty:
        # Get past transactions for a generic matching if exact user not found
        user_txn = _transactions_df[_transactions_df['customer_id'] == state['user_id']]
        if user_txn.empty:
            # Fallback to random popular items for cold start
            user_txn = _transactions_df.head(5)
            
        for _, row in user_txn.iterrows():
            user_history.append({"article_id": row['article_id'], "date": row['t_dat']})
            
    state['user_history'] = user_history
    return state

def candidate_retrieval_node(state: RecommendationState) -> RecommendationState:
    print(f"--> [Node: candidate_retrieval_node] Finding candidates via CLIP based on context")
    # For a real system we'd compute cosine similarity between context (weather + history)
    # and product images/descriptions.
    
    weather = state.get('weather_context', {})
    temp = weather.get('temperature_celsius', 25.0)
    precip = weather.get('precipitation_mm', 0.0)
    
    # Formulate a search query based on weather
    query_terms = ["clothes"]
    if precip > 0:
        query_terms.append("raincoat or waterproof")
    elif temp > 30:
        query_terms.append("summer light t-shirt shorts")
    elif temp < 15:
        query_terms.append("winter jacket sweater")
    
    search_query = " ".join(query_terms)
    print(f"    - Implicit Context Query: '{search_query}'")
    
    # In a full run, we'd use src.embeddings.get_text_embedding(search_query) 
    # and compare against pre-computed image embeddings of styles_df.
    # Here we mock the embedding search matching to candidate subset due to compute limits.
    
    global _styles_df, _inventory_df
    candidates = []
    
    # Match against our synthetic inventory universe
    available_pids = _inventory_df['product_id'].unique()
    matched_items = _styles_df[_styles_df['id'].isin(available_pids)].head(10)
    
    for _, row in matched_items.iterrows():
        candidates.append({
            "product_id": row['id'],
            "category": row['masterCategory'],
            "subCategory": row['subCategory']
        })
             
    state['candidate_products'] = candidates
    return state

def inventory_filter_node(state: RecommendationState) -> RecommendationState:
    print(f"--> [Node: inventory_filter_node] Smart Agentic Routing & Filtering")
    global _inventory_df
    
    recommendations = []
    agent_logs = []
    
    # Pre-Orchestration Tracking
    pre_sla_fulfilled = 0
    total_candidates = len(state.get('candidate_products', []))
    
    for candidate in state.get('candidate_products', []):
        pid = candidate['product_id']
        
        # Verify against inventory
        if _inventory_df is not None and not _inventory_df.empty:
            stock_info = _inventory_df[_inventory_df['product_id'] == pid].copy()
            
            if stock_info.empty:
                continue
                
            total_stock = stock_info['current_stock'].sum()
            threshold = stock_info['reorder_threshold'].mean()
            
            candidate['available_stock'] = int(total_stock)
            recommendations.append(candidate)
            
            # Predict Demand factor conceptually 
            # (In reality we'd call forecasting.predict_demand here, but keeping it fast)
            demand_weight = 1.0
            precip = state.get('weather_context', {}).get('precipitation_mm', 0.0)
            if precip > 5.0 and candidate['category'].lower() == 'apparel':
                 demand_weight = 1.8
                 
            forecasted_short_term_demand = int(threshold * demand_weight)
            
            if total_stock >= forecasted_short_term_demand:
                pre_sla_fulfilled += 1
                continue
                
            # AGENT LOGIC TRIGGERED: Demand > Stock
            # Priority Score Calculation
            current_stock_safe = max(1, total_stock)
            priority_score = forecasted_short_term_demand / current_stock_safe
            
            # Identify Donor and Target Warehouses
            target_wh = stock_info.sort_values(by='current_stock').iloc[0]
            donor_candidates = stock_info[stock_info['current_stock'] > threshold].copy()
            
            if not donor_candidates.empty:
                # Add geo-spatial cost proxy
                # Hash target pincode and donor pincode lengths to simulate Haversine distance
                donor_candidates['cost_factor'] = donor_candidates['pincode'].apply(
                    lambda p: abs(len(str(p)) - len(str(target_wh['pincode']))) * 1.5 + 2.0
                )
                
                # Smarter Selection: Maximize surplus, minimize distance cost
                donor_candidates['donor_score'] = donor_candidates['current_stock'] / donor_candidates['cost_factor']
                best_donor = donor_candidates.sort_values(by='donor_score', ascending=False).iloc[0]
                
                transfer_qty = int(forecasted_short_term_demand - target_wh['current_stock'])
                transfer_qty = min(transfer_qty, int(best_donor['current_stock'] - threshold))
                
                if transfer_qty > 0:
                    agent_logs.append({
                        "type": "transfer",
                        "priority": round(priority_score, 2),
                        "log": f"Transfer {transfer_qty} units of Product {pid} from {best_donor['warehouse_id']} -> {target_wh['warehouse_id']} due to forecasted demand spike.",
                        "cost": best_donor['cost_factor']
                    })
            else:
                agent_logs.append({
                     "type": "reorder",
                     "priority": round(priority_score, 2),
                     "log": f"Reorder Alert! Product {pid} is critically low across all nodes.",
                     "cost": 50.0 # High penalty for stockout
                })
                 
    state['final_recommendations'] = recommendations
    state['forecast_alerts'] = agent_logs
    
    # Simple SLA calculation
    total = max(1, total_candidates)
    transfers = len([l for l in agent_logs if l['type'] == 'transfer'])
    
    state['metrics'] = {
        "pre_sla_fulfilled": round((pre_sla_fulfilled / total) * 100, 2),
        "post_sla_fulfilled": round(((pre_sla_fulfilled + transfers) / total) * 100, 2),
        "sla_improvement": round((transfers / total) * 100, 2)
    }
    
    return state

def build_graph() -> StateGraph:
    """
    Builds and compiles the LangGraph agent orchestration.
    """
    workflow = StateGraph(RecommendationState)
    
    # Add nodes
    workflow.add_node("weather", fetch_weather_node)
    workflow.add_node("history", fetch_history_node)
    workflow.add_node("retrieval", candidate_retrieval_node)
    workflow.add_node("inventory", inventory_filter_node)
    
    # Add edges
    workflow.set_entry_point("weather")
    workflow.add_edge("weather", "history")
    workflow.add_edge("history", "retrieval")
    workflow.add_edge("retrieval", "inventory")
    workflow.add_edge("inventory", END)
    
    return workflow.compile()
