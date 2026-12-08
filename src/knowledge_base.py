"""
Local knowledge sources used to answer specific questions.

* ProductCatalog - product details from data/products.json
* OrderDatabase  - a *simulated* order management system loaded from
                   data/orders.json. A real deployment would query the
                   company's order database; here we keep a per-session copy
                   in memory so that cancellations and returns made during a
                   chat are visible later in the same chat, without changing
                   the JSON file.
"""
from __future__ import annotations

import copy
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional

from src.config import ORDERS_PATH, PRODUCTS_PATH


def _load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class ProductCatalog:
    def __init__(self, products: List[dict]):
        self.products = products
        self._by_name: Dict[str, dict] = {p["name"].lower(): p for p in products}

    @classmethod
    def from_json(cls, path: Path = PRODUCTS_PATH) -> "ProductCatalog":
        return cls(_load_json(path))

    def get(self, name: str) -> Optional[dict]:
        return self._by_name.get((name or "").lower())

    def names(self) -> List[str]:
        return [p["name"] for p in self.products]


class OrderDatabase:
    """In-memory copy of the sample orders, plus the business rules for each request."""

    def __init__(self, orders: List[dict]):
        self._orders: Dict[str, dict] = {o["order_id"].upper(): copy.deepcopy(o) for o in orders}

    @classmethod
    def from_json(cls, path: Path = ORDERS_PATH) -> "OrderDatabase":
        return cls(_load_json(path))

    def get(self, order_id: str) -> Optional[dict]:
        return self._orders.get((order_id or "").upper())

    def order_ids(self) -> List[str]:
        return list(self._orders)

    # ----------------------------------------------------------- business rules
    def resolve(self, intent: str, order: dict) -> str:
        """Decide the outcome of a request for an order.

        Returns an outcome key that matches a template in
        data/response_templates.json -> "orders" -> intent -> outcome.
        Cancellations and returns update the in-memory order.
        """
        status = order["status"]

        if intent == "order_status":
            if status == "Shipped" and order.get("delayed"):
                return "Delayed"
            return status

        if intent == "order_cancellation":
            if status == "Processing":
                order["status"] = "Cancelled"
                today = date.today()
                order["refund"] = {"status": "Initiated", "amount": order["amount"],
                                   "date": today.isoformat(),
                                   "expected_by": (today + timedelta(days=7)).isoformat()}
                return "cancelled_now"
            return {"Shipped": "already_shipped", "Out for Delivery": "already_shipped",
                    "Delivered": "already_delivered", "Cancelled": "already_cancelled"}.get(status, "already_returned")

        if intent == "refund_request":
            refund = order.get("refund")
            if refund:
                return "refund_completed" if refund["status"] == "Completed" else "refund_initiated"
            return "no_refund_delivered" if status == "Delivered" else "no_refund_active"

        if intent == "return_request":
            if status == "Delivered":
                if not order.get("return_eligible"):
                    return "return_window_closed"
                order["status"] = "Return Requested"
                return "return_created"
            return {"Return Requested": "return_already_requested", "Returned": "already_returned",
                    "Cancelled": "cancelled"}.get(status, "not_delivered")

        if intent == "delivery_issues":
            if status == "Processing":
                return "not_shipped"
            if status in ("Shipped", "Out for Delivery"):
                return "delayed" if order.get("delayed") else "in_transit"
            if status == "Delivered":
                return "delivered_not_received"
            return "cancelled" if status == "Cancelled" else "returned"

        raise ValueError(f"'{intent}' is not an order-related intent")


# Outcomes for which the bot also opens a support ticket for a human agent.
TICKET_OUTCOMES = {
    "delivered_not_received": "Order marked delivered but not received",
    "delayed": "Delayed shipment flagged by customer",
}
