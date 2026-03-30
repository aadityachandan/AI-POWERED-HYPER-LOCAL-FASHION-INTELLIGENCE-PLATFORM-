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
from typing import Optional
from collections import defaultdict
import math


# ── Inventory State Manager ──────────────────────────────────────────────────

class InventoryManager:
    def __init__(self, inventory_records: list[dict]):
        # Index: {(product_id, warehouse_id, size): record}
        self.stock: dict[tuple, dict] = {}
        for r in inventory_records:
            key = (r["product_id"], r["warehouse_id"], r.get("size", "M"))
            self.stock[key] = dict(r)

    def get_stock(self, product_id: str, warehouse_id: str, size: str = "M") -> int:
        key = (product_id, warehouse_id, size)
        return self.stock.get(key, {}).get("current_stock", 0)

    def get_warehouse_stock(self, warehouse_id: str) -> list[dict]:
        return [v for k, v in self.stock.items() if k[1] == warehouse_id]

    def get_product_stock_all(self, product_id: str) -> list[dict]:
        return [v for k, v in self.stock.items() if k[0] == product_id]

    def transfer(
        self,
        product_id: str,
        size: str,
        from_wh: str,
        to_wh: str,
        units: int,
    ) -> dict:
        """Execute a transfer between warehouses."""
        from_key = (product_id, from_wh, size)
        to_key = (product_id, to_wh, size)

        from_record = self.stock.get(from_key)
        if not from_record or from_record["current_stock"] < units:
            available = from_record["current_stock"] if from_record else 0
            return {
                "success": False,
                "error": f"Insufficient stock at {from_wh}: {available} < {units}",
            }

        self.stock[from_key]["current_stock"] -= units
        self.stock[from_key]["last_updated"] = datetime.now().isoformat()

        if to_key in self.stock:
            self.stock[to_key]["current_stock"] += units
            self.stock[to_key]["last_updated"] = datetime.now().isoformat()
        else:
            # Create record at destination
            self.stock[to_key] = {
                **from_record,
                "warehouse_id": to_wh,
                "current_stock": units,
                "last_updated": datetime.now().isoformat(),
            }

        return {"success": True, "transferred": units}


# ── Warehouse Proximity Graph ────────────────────────────────────────────────

WAREHOUSE_COORDS = {
    "W1":  (13.0827, 80.2707),  # Chennai Central
    "W2":  (13.0600, 80.2500),  # Chennai South
    "W3":  (13.1200, 80.2900),  # Chennai North
    "W4":  (13.0300, 80.2800),  # Chennai OMR
    "W5":  (13.0900, 80.2300),  # Chennai Anna Nagar
    "W6":  (19.0760, 72.8777),  # Mumbai CST
    "W7":  (19.1176, 72.9060),  # Mumbai Andheri
    "W8":  (19.0550, 72.8350),  # Mumbai Bandra
    "W9":  (28.6139, 77.2090),  # Delhi CP
    "W10": (28.5355, 77.3910),  # Delhi Noida
    "W11": (12.9716, 77.5946),  # Bangalore MG Road
    "W12": (12.9352, 77.6245),  # Bangalore Koramangala
}

SAME_CITY_GROUPS = {
    "Chennai": ["W1", "W2", "W3", "W4", "W5"],
    "Mumbai":  ["W6", "W7", "W8"],
    "Delhi":   ["W9", "W10"],
    "Bangalore": ["W11", "W12"],
}

CITY_OF = {wh: city for city, whs in SAME_CITY_GROUPS.items() for wh in whs}


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


def nearest_warehouses(target_wh: str, candidate_whs: list[str], n: int = 3) -> list[tuple]:
    """Return nearest warehouses by distance."""
    t_lat, t_lon = WAREHOUSE_COORDS.get(target_wh, (0, 0))
    distances = []
    for wh in candidate_whs:
        if wh == target_wh:
            continue
        lat, lon = WAREHOUSE_COORDS.get(wh, (0, 0))
        dist = haversine_km(t_lat, t_lon, lat, lon)
        distances.append((dist, wh))
    distances.sort()
    return distances[:n]


# ── Reallocation Decision Logic ──────────────────────────────────────────────

TRANSFER_OVERHEAD_KM_THRESHOLD = 25  # Only transfer within city if < 25 km
SLA_CRITICAL_THRESHOLD = 0.3  # if stock covers < 30% of forecasted demand → critical
SURPLUS_THRESHOLD = 2.5  # warehouse with 2.5× expected demand → surplus donor


class InventoryAgent:
    def __init__(
        self,
        inventory_manager: InventoryManager,
        catalogue: list[dict],
    ):
        self.inv = inventory_manager
        self.catalogue = {p["product_id"]: p for p in catalogue}
        self.action_log: list[dict] = []

    def _log(self, action: str, details: dict, reasoning: str):
        entry = {
            "timestamp": datetime.now().isoformat(),
            "action": action,
            "details": details,
            "reasoning": reasoning,
            "status": "executed",
        }
        self.action_log.append(entry)
        return entry

    def analyse_coverage(
        self,
        sku_forecasts: list[dict],
    ) -> list[dict]:
        """
        For each forecasted SKU, compute stock coverage ratio at relevant warehouse.
        Returns list of (product, warehouse, coverage_ratio, action_needed).
        """
        analysis = []
        for fc in sku_forecasts:
            pid = fc["product_id"]
            pincode = fc.get("pincode", "")
            demand_24h = fc["total_forecast_24h"]

            # Find warehouse serving this pincode
            from data_generator import WAREHOUSE_PINCODE_MAP
            serving_wh = next(
                (wh for wh, pc in WAREHOUSE_PINCODE_MAP.items() if pc == pincode),
                None,
            )
            if not serving_wh:
                continue

            # Sum stock at serving warehouse (all sizes)
            wh_stock = sum(
                r["current_stock"]
                for r in self.inv.get_product_stock_all(pid)
                if r["warehouse_id"] == serving_wh
            )

            coverage = wh_stock / demand_24h if demand_24h > 0 else 999

            analysis.append({
                "product_id": pid,
                "product_name": fc["product_name"],
                "category": fc.get("category", ""),
                "warehouse_id": serving_wh,
                "pincode": pincode,
                "forecasted_demand_24h": demand_24h,
                "current_stock": wh_stock,
                "coverage_ratio": round(coverage, 2),
                "is_critical": coverage < SLA_CRITICAL_THRESHOLD,
                "is_low": coverage < 0.6,
                "peak_hour": fc.get("peak_hour"),
                "peak_forecast": fc.get("peak_forecast"),
            })

        return sorted(analysis, key=lambda x: x["coverage_ratio"])

    def generate_reallocation_plan(
        self,
        sku_forecasts: list[dict],
        max_actions: int = 15,
    ) -> list[dict]:
        """
        Main agentic decision loop.
        Generates a sequence of transfer actions to prevent SLA breaches.
        """
        actions = []
        coverage = self.analyse_coverage(sku_forecasts)
        critical = [c for c in coverage if c["is_critical"] or c["is_low"]]

        for deficit_item in critical[:max_actions]:
            pid = deficit_item["product_id"]
            target_wh = deficit_item["warehouse_id"]
            needed = max(1, math.ceil(
                deficit_item["forecasted_demand_24h"] - deficit_item["current_stock"]
            ))

            # Find donor warehouses in same city with surplus
            city = CITY_OF.get(target_wh)
            city_whs = SAME_CITY_GROUPS.get(city, []) if city else list(WAREHOUSE_COORDS.keys())
            donor_candidates = [w for w in city_whs if w != target_wh]

            if not donor_candidates:
                # Cross-city if needed
                donor_candidates = [w for w in WAREHOUSE_COORDS if w != target_wh]

            # Sort donors by stock surplus
            donors = []
            for donor_wh in donor_candidates:
                donor_stock = sum(
                    r["current_stock"]
                    for r in self.inv.get_product_stock_all(pid)
                    if r["warehouse_id"] == donor_wh
                )
                donor_expected = 5  # rough baseline
                surplus = donor_stock - donor_expected
                if surplus > 0:
                    dist, _ = nearest_warehouses(target_wh, [donor_wh], 1)[0] if \
                        nearest_warehouses(target_wh, [donor_wh], 1) else (999, None)
                    donors.append((donor_wh, surplus, dist))

            donors.sort(key=lambda x: (-x[1], x[2]))  # most surplus, nearest first

            for donor_wh, surplus, dist in donors[:2]:
                transfer_qty = min(needed, max(1, int(surplus * 0.6)))
                if transfer_qty < 1:
                    continue

                product = self.catalogue.get(pid, {})
                urgency = "🔴 CRITICAL" if deficit_item["is_critical"] else "🟡 LOW"

                reasoning = (
                    f"{urgency}: {product.get('name', pid)} at {target_wh} "
                    f"(pincode {deficit_item['pincode']}) has only {deficit_item['current_stock']} units "
                    f"against forecasted demand of {deficit_item['forecasted_demand_24h']:.0f} "
                    f"(coverage {deficit_item['coverage_ratio']:.0%}). "
                    f"Peak demand spike expected at {deficit_item.get('peak_hour', '?')}:00. "
                    f"Donor {donor_wh} has {surplus} surplus units ({dist:.1f} km away)."
                )

                result = self.inv.transfer(pid, "M", donor_wh, target_wh, transfer_qty)

                action = self._log(
                    action="TRANSFER",
                    details={
                        "product_id": pid,
                        "product_name": product.get("name", pid),
                        "category": product.get("category", ""),
                        "from_warehouse": donor_wh,
                        "to_warehouse": target_wh,
                        "units": transfer_qty,
                        "size": "M",
                        "distance_km": round(dist, 1),
                        "urgency": deficit_item["is_critical"],
                        "forecasted_demand": deficit_item["forecasted_demand_24h"],
                        "previous_stock": deficit_item["current_stock"],
                        "new_stock": deficit_item["current_stock"] + transfer_qty,
                        "coverage_after": round(
                            (deficit_item["current_stock"] + transfer_qty)
                            / max(deficit_item["forecasted_demand_24h"], 1),
                            2,
                        ),
                        "execution_status": result.get("success", False),
                    },
                    reasoning=reasoning,
                )
                actions.append(action)
                needed -= transfer_qty
                if needed <= 0:
                    break

        # Post-action: generate reorder recommendations for consistently low stock
        for item in coverage:
            if item["coverage_ratio"] < 0.4 and item["current_stock"] < item.get("reorder_threshold", 10):
                product = self.catalogue.get(item["product_id"], {})
                action = self._log(
                    action="REORDER_FLAG",
                    details={
                        "product_id": item["product_id"],
                        "product_name": product.get("name", item["product_id"]),
                        "warehouse_id": item["warehouse_id"],
                        "recommended_reorder_qty": max(20, math.ceil(item["forecasted_demand_24h"] * 2)),
                        "current_stock": item["current_stock"],
                    },
                    reasoning=(
                        f"Stock critically low at {item['warehouse_id']} even after reallocation. "
                        f"Recommend supplier reorder to restore safety stock."
                    ),
                )
                actions.append(action)

        return actions

def estimate_fulfillment_improvement(actions: list) -> dict:
    base_fulfillment = 73  # Before orchestration

    # Count action types
    transfers = sum(1 for a in actions if "TRANSFER" in str(a))
    restocks = sum(1 for a in actions if "RESTOCK" in str(a))
    urgent = sum(1 for a in actions if "URGENT" in str(a))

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
def check_inventory(products, inventory_df, user_pincode):
    available = []

    for item in products:
        pid = str(item["id"])

        stock_rows = inventory_df[
            inventory_df["product_id"].astype(str) == pid
        ]

        if stock_rows.empty:
            continue

        if (stock_rows["current_stock"] > 0).any():
            available.append(item)

    return available

def restock_decision(product_id, inventory_df, demand):
    """
    Decide whether to restock based on forecasted demand
    """

    try:
        # Ensure matching type
        product_id = int(product_id)

        row = inventory_df[inventory_df["product_id"].astype(int) == product_id]

        if len(row) == 0:
            return {
                "error": "Product not found in inventory"
            }

        stock = int(row.iloc[0]["current_stock"])

        if stock < demand:
            return {
                "action": "RESTOCK",
                "current_stock": stock,
                "forecasted_demand": round(demand, 2)
            }
        else:
            return {
                "action": "STOCK_OK",
                "current_stock": stock,
                "forecasted_demand": round(demand, 2)
            }

    except Exception as e:
        return {}

def smart_inventory_decision(product_id, inventory_df, demand, pincode):
   
    product_id = int(product_id)

    rows = inventory_df[inventory_df["product_id"].astype(int) == product_id]

    if len(rows) == 0:
        return {"error": "Product not found"}

    # ─────────────────────────────
    # STEP 1: LOCAL STOCK CHECK
    # ─────────────────────────────
    local = rows[rows["pincode"] == pincode]
    local_stock = local["current_stock"].sum()

    if local_stock >= demand:
        return {
            "action": "STOCK_OK",
            "current_stock": int(local_stock),
            "forecasted_demand": int(demand),
            "reason": "Local warehouse sufficient"
        }

    # ─────────────────────────────
    # STEP 2: FIND BEST WAREHOUSE(S)
    # ─────────────────────────────
    other = rows[rows["pincode"] != pincode]

    def distance_score(p1, p2):
        return abs(int(p1) - int(p2)) / 1000

    candidates = []

    for _, row in other.iterrows():
        stock = row["current_stock"]
        if stock <= 0:
            continue

        dist = distance_score(row["pincode"], pincode)

        # Better scoring (distance matters more now)
        score = (stock * 0.7) - (dist * 1.5)

        candidates.append({
            "warehouse": row["warehouse_id"],
            "stock": stock,
            "pincode": row["pincode"],
            "distance": dist,
            "score": score
        })

    # Sort best → worst
    candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)

    # ─────────────────────────────
    # STEP 3: MULTI-WAREHOUSE PICK
    # ─────────────────────────────
    moves = []
    remaining = demand

    for c in candidates:
        if remaining <= 0:
            break

        move_qty = min(c["stock"], remaining)

        moves.append({
            "from_warehouse": c["warehouse"],
            "quantity": int(move_qty),
            "distance": round(c["distance"], 2)
        })

        remaining -= move_qty

    # ─────────────────────────────
    # STEP 4: DECISION OUTPUT
    # ─────────────────────────────
    if len(moves) > 0 and remaining <= 0:
        return {
            "action": "MOVE_STOCK",
            "strategy": "MULTI_WAREHOUSE_OPTIMIZED",
            "moves": moves,
            "to_pincode": pincode,
            "reason": "Demand fulfilled using nearest + high stock warehouses"
        }

    # ─────────────────────────────
    # STEP 5: PARTIAL + REORDER
    # ─────────────────────────────
    if len(moves) > 0 and remaining > 0:
        return {
            "action": "PARTIAL_MOVE_AND_REORDER",
            "moves": moves,
            "remaining_demand": int(remaining),
            "reason": "Partial stock available, rest needs reorder"
        }

    # ─────────────────────────────
    # STEP 6: FULL REORDER
    # ─────────────────────────────
    return {
        "action": "REORDER",
        "forecasted_demand": int(demand),
        "reason": "No warehouse has stock"
    }

def format_agent_log(actions):
    logs = []

    for a in actions:
        details = a.get("details", {})
        reasoning = a.get("reasoning", "")

        if a["action"] == "TRANSFER":
            log = f"""
Transfer {details.get('units')} units of SKU-{details.get('product_id')}
from {details.get('from_warehouse')} → {details.get('to_warehouse')}
Reason: {reasoning}
""".strip()

        elif a["action"] == "REORDER_FLAG":
            log = f"""
Reorder triggered for SKU-{details.get('product_id')}
at {details.get('warehouse_id')}
Reason: {reasoning}
""".strip()

        else:
            log = f"{a['action']} | {reasoning}"

        logs.append(log)

    return logs
