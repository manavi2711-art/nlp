"""
Response generation.

Turns the decisions made by the chatbot into customer-facing text using the
editable templates in data/response_templates.json:

* intent templates (greeting, goodbye, fallback, ask for order ID, ...)
* order templates filled with details from the order database
* product templates filled from the product catalogue
* FAQ answers
* sentiment-based tone: an empathetic opening for negative messages and a
  polite acknowledgement for positive ones
* short notes that repeat back useful entities (e-mail, amount, date)
"""
from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from src.config import CURRENCY_SYMBOL, STORE_NAME, SUPPORT_PHONE, TEMPLATES_PATH

# Intents whose replies are already conversational - no sentiment prefix needed.
NO_TONE_INTENTS = {"greeting", "goodbye", "human_agent"}


class _SafeDict(dict):
    """str.format_map helper: missing fields show as 'N/A' instead of crashing."""

    def __missing__(self, key):
        return "N/A"


def format_amount(value) -> str:
    if value is None:
        return "N/A"
    return f"{CURRENCY_SYMBOL}{value:,.0f}"


def format_date(value: Optional[str]) -> str:
    """'2026-12-10' -> '10 Dec 2026' (other text is returned unchanged)."""
    if not value:
        return "N/A"
    try:
        return datetime.strptime(value, "%Y-%m-%d").strftime("%d %b %Y")
    except ValueError:
        return value


class ResponseGenerator:
    def __init__(self, templates: dict, rng: Optional[random.Random] = None):
        self.templates = templates
        self.rng = rng or random.Random()
        self.common = {"store_name": STORE_NAME, "support_phone": SUPPORT_PHONE}

    @classmethod
    def from_json(cls, path: Path = TEMPLATES_PATH, rng: Optional[random.Random] = None) -> "ResponseGenerator":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f), rng)

    # ------------------------------------------------------------- basics
    def _fill(self, template: str, **fields) -> str:
        return template.format_map(_SafeDict({**self.common, **fields}))

    def _pick(self, options) -> str:
        return self.rng.choice(options) if isinstance(options, list) else options

    def simple(self, key: str, **fields) -> str:
        """Reply from a top-level template key such as 'greeting' or 'fallback'."""
        return self._fill(self._pick(self.templates[key]), **fields)

    def ask_order_id(self, intent: str) -> str:
        return self._fill(self.templates["ask_order_id"][intent])

    def confirm_order(self, intent: str, order: dict) -> str:
        return self._fill(self.templates["confirm_order"][intent], **self.order_fields(order))

    # ------------------------------------------------------------- orders
    @staticmethod
    def order_fields(order: dict) -> dict:
        refund = order.get("refund") or {}
        return {
            "order_id": order["order_id"],
            "product": order.get("product"),
            "status": order.get("status"),
            "amount": format_amount(order.get("amount")),
            "courier": order.get("courier") or "our courier partner",
            "tracking_id": order.get("tracking_id") or "N/A",
            "expected_delivery": format_date(order.get("expected_delivery")),
            "delivered_date": format_date(order.get("delivered_date")),
            "return_window_ends": format_date(order.get("return_window_ends")),
            "return_id": "RET" + order["order_id"].upper().replace("ORD", ""),
            "refund_status": refund.get("status", "Not applicable"),
            "refund_amount": format_amount(refund.get("amount")),
            "refund_date": format_date(refund.get("date")),
            "refund_expected_by": format_date(refund.get("expected_by")),
        }

    def order_response(self, intent: str, outcome: str, order: dict, ticket_id: Optional[str] = None) -> str:
        template = self.templates["orders"][intent][outcome]
        return self._fill(template, ticket_id=ticket_id or "N/A", **self.order_fields(order))

    # ------------------------------------------------------------- products
    def product_response(self, product: dict) -> str:
        stock = product.get("stock", 0)
        availability = f"In stock ({stock} units)" if stock > 0 else "Currently out of stock - tap 'Notify Me' on the product page"
        return self._fill(
            self.templates["product_details"],
            name=product["name"],
            price=format_amount(product.get("price")),
            availability=availability,
            colours=", ".join(product.get("colours", [])) or "N/A",
            warranty=product.get("warranty", "N/A"),
            description=product.get("description", ""),
        )

    def product_choice(self, product_names: List[str]) -> str:
        return self._fill(self.templates["product_choice"], product_list=", ".join(product_names))

    # ------------------------------------------------------------- tone & notes
    def apply_sentiment(self, text: str, sentiment: str, intent: str,
                        add_prefix: bool = True, offer_agent: bool = True) -> str:
        """Adjust the tone of a reply to the customer's sentiment.

        negative -> empathetic opening + offer of a human agent
        positive -> polite acknowledgement
        neutral  -> reply unchanged
        """
        if intent in NO_TONE_INTENTS or sentiment not in ("positive", "negative"):
            return text
        if add_prefix:
            text = f"{self._pick(self.templates['sentiment_prefix'][sentiment])} {text}"
        if sentiment == "negative" and offer_agent:
            text += "\n\n" + self.templates["negative_suffix"]
        return text

    def entity_notes(self, intent: str, entities) -> List[str]:
        """Repeat back e-mails, amounts, dates and phone numbers found by the rules."""
        relevant = {
            "account_issues": ("EMAIL", "PHONE"),
            "payment_issues": ("MONEY", "DATE"),
            "refund_request": ("MONEY",),
            "delivery_issues": ("DATE",),
            "order_status": ("DATE",),
        }.get(intent, ())
        notes = []
        for label in relevant:
            entity = entities.first(label)
            if entity is not None and entity.source != "spacy":
                notes.append(self._fill(self.templates["entity_notes"][label], value=entity.value))
        return notes

    def escalation(self, ticket_id: str, automatic: bool = False) -> str:
        key = "auto_escalation" if automatic else "escalation"
        return self._fill(self.templates[key], ticket_id=ticket_id)
