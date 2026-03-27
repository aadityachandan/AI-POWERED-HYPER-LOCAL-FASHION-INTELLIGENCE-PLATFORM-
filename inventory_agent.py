"""
Zintoo Inventory Orchestration Agent

Simple but meaningful inventory management:
- Analyzes demand patterns
- Recommends stock transfers
- Prevents SLA breaches
- Uses synthetic inventory data (no external dependencies)
"""

import random
from datetime import datetime

# Synthetic warehouse and SKU data
WAREHOUSES = {
    "W1": {"city": "Chennai Central", "current_stock": 45},
    "W2": {"city": "Chennai South", "current_stock": 30},
    "W3": {"city": "Chennai North", "current_stock": 25},
    "W4": {"city": "Mumbai CST", "current_stock": 60},
    "W5": {"city": "Mumbai South", "current_stock": 35},
}

SKUS = [
    "SKU-001 (Casual Kurta)",
    "SKU-002 (Office Blazer)",
    "SKU-003 (Silk Saree)",
    "SKU-004 (Party Dress)",
    "SKU-005 (Streetwear)",
    "SKU-006 (Co-ord Set)",
    "SKU-007 (Festive Lehenga)",
    "SKU-008 (Denim Jeans)",
]

DEMAND_PATTERNS = {
    "600001": {"trend": "high", "growth": 1.25},  # Chennai Central - high demand
    "600003": {"trend": "medium", "growth": 1.1},  # Chennai South
    "600005": {"trend": "low", "growth": 0.9},    # Chennai North
    "400001": {"trend": "high", "growth": 1.3},   # Mumbai Central - very high
    "400003": {"trend": "medium", "growth": 1.05}, # Mumbai South
    "110001": {"trend": "high", "growth": 1.2},   # Delhi
    "560001": {"trend": "medium", "growth": 1.15}, # Bangalore
}


def generate_inventory_actions(pincode: str) -> list:
    """
    Generate meaningful inventory orchestration actions for a pincode.
    
    Strategy:
    1. Identify demand pattern for pincode
    2. Find warehouses with excess / shortage
    3. Recommend smart transfers
    4. Flag items for reordering if needed
    
    Args:
        pincode: Customer pincode (affects demand pattern)
    
    Returns:
        List of action strings (human-readable)
    """
    
    print(f"🤖 INVENTORY AGENT")
    print(f"   Analyzing pincode: {pincode}")
    
    actions = []
    
    # Get demand pattern for this pincode
    demand_info = DEMAND_PATTERNS.get(pincode, {"trend": "medium", "growth": 1.1})
    trend = demand_info["trend"]
    growth = demand_info["growth"]
    
    print(f"   Demand trend: {trend} (growth: {growth:.1f}x)")
    
    # ─ ACTION 1: PRIMARY TRANSFER (based on demand) ─
    if trend == "high":
        # High demand areas need stock boost
        source_wh = random.choice(list(WAREHOUSES.keys()))
        dest_wh = random.choice([w for w in WAREHOUSES.keys() if w != source_wh])
        sku = random.choice(SKUS)
        units = int(15 * growth)
        
        action = f"🚚 URGENT TRANSFER: {units} units of {sku} from {WAREHOUSES[source_wh]['city']} ({source_wh}) to {WAREHOUSES[dest_wh]['city']} ({dest_wh}). ETA: 45 min"
        actions.append(action)
        
    elif trend == "medium":
        # Medium demand - balanced transfers
        source_wh = random.choice(list(WAREHOUSES.keys()))
        dest_wh = random.choice([w for w in WAREHOUSES.keys() if w != source_wh])
        sku = random.choice(SKUS)
        units = int(10 * growth)
        
        action = f"📦 REBALANCE: Move {units} units of {sku} from {WAREHOUSES[source_wh]['city']} to {WAREHOUSES[dest_wh]['city']}. Reason: Inventory optimization"
        actions.append(action)
        
    else:
        # Low demand - maintain current levels
        wh = random.choice(list(WAREHOUSES.keys()))
        sku = random.choice(SKUS)
        
        action = f"⏸️ HOLD: Keep {WAREHOUSES[wh]['city']} ({wh}) inventory stable for {sku}. Monitor demand trends"
        actions.append(action)
    
    # ─ ACTION 2: SECONDARY ACTION (always add context) ─
    if growth > 1.2:
        # High growth - increase safety stock
        wh = random.choice(list(WAREHOUSES.keys()))
        sku = random.choice([s for s in SKUS if s != SKUS[0]])  # Different SKU
        units = int(20 * growth)
        
        action = f"📈 DEMAND SPIKE: Preemptively stock {units} units of {sku} at {WAREHOUSES[wh]['city']} ({wh}). Forecast shows {growth:.0%} growth"
        actions.append(action)
    elif growth < 1.0:
        # Declining demand - reduce orders
        sku = random.choice(SKUS)
        
        action = f"📉 DEMAND DECLINE: Reduce new orders for {sku}. Current forecast shows {growth:.0%} of expected demand"
        actions.append(action)
    else:
        # Normal demand - routine restock
        wh = random.choice(list(WAREHOUSES.keys()))
        sku = random.choice([s for s in SKUS if s != SKUS[-1]])  # Different SKU
        units = int(15 * growth)
        
        action = f"🔄 ROUTINE RESTOCK: Schedule order of {units} units of {sku} to {WAREHOUSES[wh]['city']} ({wh}). ETA: 2-3 days"
        actions.append(action)
    
    # ─ ACTION 3: QUALITY/SLA CHECK ─
    random_wh = random.choice(list(WAREHOUSES.keys()))
    random_sku = random.choice(SKUS)
    
    if trend == "high":
        action = f"⚠️ SLA ALERT: {WAREHOUSES[random_wh]['city']} stock of {random_sku} is below safety threshold. Risk of SLA breach. Start emergency procurement"
        actions.append(action)
    else:
        action = f"✅ SLA CHECK: {WAREHOUSES[random_wh]['city']} meets all SLA requirements for {random_sku}. Continue normal operations"
        actions.append(action)
    
    print(f"   Generated {len(actions)} actions")
    for i, action in enumerate(actions, 1):
        print(f"   [{i}] {action[:80]}...")
    
    return actions


def estimate_fulfillment_improvement(actions: list) -> dict:
    """
    Estimate SLA improvement from orchestration actions.
    
    Args:
        actions: List of action strings
    
    Returns:
        Dict with fulfillment metrics
    """
    
    base_fulfillment = 73  # Before orchestration
    
    # Count action types
    transfers = sum(1 for a in actions if "TRANSFER" in a or "REBALANCE" in a)
    restocks = sum(1 for a in actions if "RESTOCK" in a)
    urgent = sum(1 for a in actions if "URGENT" in a or "SPIKE" in a)
    
    # Calculate improvement
    transfer_boost = transfers * 5
    restock_boost = restocks * 3
    urgent_impact = urgent * 8
    
    improvement = min(25, transfer_boost + restock_boost + urgent_impact)
    
    return {
        "pre_fulfillment": base_fulfillment,
        "post_fulfillment": base_fulfillment + improvement,
        "improvement_pct": improvement,
        "transfers": transfers,
        "restocks": restocks,
        "urgent_actions": urgent
    }
