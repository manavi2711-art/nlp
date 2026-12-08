"""
Named Entity Recognition (NER) for customer messages.

Three techniques are combined:

1. Rule-based regular expressions for structured entities
       ORDER_ID   ORD1024, order no 1024, #1024 (and a bare number such as
                  "1024" when the bot has just asked for an order ID)
       EMAIL      priya@example.com
       PHONE      9876543210, +91 98765 43210
       MONEY      Rs 500, Rs. 1,299, 499 rupees, $20 (and the rupee sign)
       DATE       05/12/2026, 2026-12-05, 5th December, Dec 5, yesterday
2. A spaCy PhraseMatcher (a gazetteer) for PRODUCT names and their aliases,
   loaded from data/products.json.
3. spaCy's pre-trained statistical NER model (en_core_web_sm), *if installed*,
   for additional DATE and MONEY mentions such as "last Friday".

When two entities overlap, the more reliable rule wins (see PRIORITY).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List, Optional

from src.config import CURRENCY_SYMBOL

# --------------------------------------------------------------------------
# Regular expressions
# --------------------------------------------------------------------------
MONTHS = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
          r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")

ORDER_ID_PATTERNS = [
    re.compile(r"\bORD[\s#:-]?(\d{3,8})\b", re.IGNORECASE),
    re.compile(r"\border\s*(?:id|no\.?|number|#)\s*(?:is|:)?\s*#?\s*(\d{3,8})\b", re.IGNORECASE),
    re.compile(r"#(\d{4,8})\b"),
]
# Only used when the bot is waiting for an order ID ("1024" -> ORD1024).
BARE_NUMBER_PATTERN = re.compile(r"(?<![\d.,])\b(\d{3,8})\b(?![\d.,])")

EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]*\w\b")
PHONE_PATTERN = re.compile(r"(?<![\d+])(?:\+91[\s-]?)?[6-9]\d{4}\s?\d{5}(?!\d)")
MONEY_PATTERNS = [
    re.compile(r"(?:₹|\brs\.?|\binr\b|\$|\busd\b)\s?\d[\d,]*(?:\.\d{1,2})?", re.IGNORECASE),
    re.compile(r"\b\d[\d,]*(?:\.\d{1,2})?\s?(?:rupees?|rs\b\.?|inr\b|dollars?|usd\b|bucks)", re.IGNORECASE),
]
DATE_PATTERNS = [
    re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{MONTHS}\b(?:,?\s+\d{{4}})?", re.IGNORECASE),
    re.compile(rf"\b{MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s+\d{{4}})?", re.IGNORECASE),
    re.compile(r"\b(?:today|yesterday|tomorrow|day before yesterday|"
               r"(?:last|this|next)\s+(?:week|month|monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b",
               re.IGNORECASE),
]
DATE_FORMATS = ["%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y", "%Y-%m-%d",
                "%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y", "%d %B", "%d %b", "%B %d", "%b %d"]

# Lower number = more reliable. Used to resolve overlapping matches.
PRIORITY = {"ORDER_ID": 0, "EMAIL": 1, "MONEY": 2, "PHONE": 3, "DATE": 4, "PRODUCT": 5,
            "ORDER_ID_CONTEXT": 6, "SPACY": 7}

SPACY_LABELS = {"DATE", "MONEY"}


@dataclass
class Entity:
    text: str      # text as written by the customer
    label: str     # ORDER_ID, EMAIL, PHONE, MONEY, DATE, PRODUCT
    value: str     # normalised value, e.g. "ORD1024", "Rs 2,500" -> "₹2,500"
    start: int
    end: int
    source: str    # "regex", "gazetteer" or "spacy"

    def to_dict(self) -> dict:
        return asdict(self)


class Entities:
    """The entities found in one message, with small lookup helpers."""

    def __init__(self, items: List[Entity]):
        self.items = items

    def first(self, label: str) -> Optional[Entity]:
        return next((e for e in self.items if e.label == label), None)

    def value(self, label: str) -> Optional[str]:
        entity = self.first(label)
        return entity.value if entity else None

    def to_list(self) -> List[dict]:
        return [e.to_dict() for e in self.items]

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return len(self.items)


class EntityExtractor:
    def __init__(self, products: Optional[List[dict]] = None, use_spacy_model: bool = True):
        self.products = products or []
        self.nlp, self.backend = self._load_spacy(use_spacy_model)
        self._alias_to_product: Dict[str, str] = {}
        for product in self.products:
            for alias in [product["name"], *product.get("aliases", [])]:
                self._alias_to_product[alias.lower()] = product["name"]
        self._product_matcher = self._build_product_matcher()

    # ----------------------------------------------------------------- setup
    @staticmethod
    def _load_spacy(use_model: bool):
        try:
            import spacy
        except ImportError:
            return None, "regex rules only (spaCy not installed)"
        if use_model:
            try:
                nlp = spacy.load("en_core_web_sm", exclude=["parser", "lemmatizer"])
                return nlp, "spaCy en_core_web_sm + rules"
            except OSError:
                pass  # model not downloaded -> blank pipeline (tokenizer only)
        return spacy.blank("en"), "spaCy blank pipeline + rules"

    def _build_product_matcher(self):
        if self.nlp is None or not self._alias_to_product:
            return None
        from spacy.matcher import PhraseMatcher

        matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")  # case-insensitive
        for alias, product_name in self._alias_to_product.items():
            matcher.add(product_name, [self.nlp.make_doc(alias)])
        return matcher

    # ------------------------------------------------------------- extraction
    def extract(self, text: str, expecting_order_id: bool = False) -> Entities:
        candidates: List[tuple] = []   # (priority, Entity)

        def add(kind: str, match: re.Match, label: str, value: str, source: str = "regex"):
            candidates.append((PRIORITY[kind], Entity(match.group(0).strip(), label, value,
                                                      match.start(), match.end(), source)))

        for pattern in ORDER_ID_PATTERNS:
            for m in pattern.finditer(text):
                add("ORDER_ID", m, "ORDER_ID", f"ORD{m.group(1)}")
        if expecting_order_id:
            for m in BARE_NUMBER_PATTERN.finditer(text):
                add("ORDER_ID_CONTEXT", m, "ORDER_ID", f"ORD{m.group(1)}")
        for m in EMAIL_PATTERN.finditer(text):
            add("EMAIL", m, "EMAIL", m.group(0).lower())
        for m in PHONE_PATTERN.finditer(text):
            add("PHONE", m, "PHONE", re.sub(r"\D", "", m.group(0))[-10:])
        for pattern in MONEY_PATTERNS:
            for m in pattern.finditer(text):
                add("MONEY", m, "MONEY", normalise_money(m.group(0)))
        for pattern in DATE_PATTERNS:
            for m in pattern.finditer(text):
                add("DATE", m, "DATE", normalise_date(m.group(0)))

        candidates.extend((PRIORITY["PRODUCT"], e) for e in self._find_products(text))
        candidates.extend((PRIORITY["SPACY"], e) for e in self._spacy_entities(text))
        return Entities(self._resolve_overlaps(candidates))

    def _find_products(self, text: str) -> List[Entity]:
        found = []
        if self._product_matcher is not None:
            doc = self.nlp.make_doc(text)
            for match_id, start, end in self._product_matcher(doc):
                span = doc[start:end]
                found.append(Entity(span.text, "PRODUCT", self.nlp.vocab.strings[match_id],
                                    span.start_char, span.end_char, "gazetteer"))
        else:  # simple fallback without spaCy
            for alias, name in self._alias_to_product.items():
                for m in re.finditer(rf"\b{re.escape(alias)}\b", text, re.IGNORECASE):
                    found.append(Entity(m.group(0), "PRODUCT", name, m.start(), m.end(), "gazetteer"))
        return found

    def _spacy_entities(self, text: str) -> List[Entity]:
        if self.nlp is None or "ner" not in self.nlp.pipe_names:
            return []
        doc = self.nlp(text)
        entities = []
        for ent in doc.ents:
            if ent.label_ not in SPACY_LABELS:
                continue
            value = normalise_money(ent.text) if ent.label_ == "MONEY" else ent.text
            entities.append(Entity(ent.text, ent.label_, value, ent.start_char, ent.end_char, "spacy"))
        return entities

    @staticmethod
    def _resolve_overlaps(candidates: List[tuple]) -> List[Entity]:
        """Keep the highest-priority (then longest) entity among overlapping matches."""
        accepted: List[Entity] = []
        for _, entity in sorted(candidates, key=lambda c: (c[0], -(c[1].end - c[1].start))):
            if all(entity.end <= other.start or entity.start >= other.end for other in accepted):
                accepted.append(entity)
        return sorted(accepted, key=lambda e: e.start)


# --------------------------------------------------------------------------
# Normalisation helpers
# --------------------------------------------------------------------------
def normalise_money(text: str) -> str:
    """'Rs. 1299' -> '₹1,299';  '$20.5' -> '$20.50'."""
    number = re.search(r"\d[\d,]*(?:\.\d+)?", text)
    if not number:
        return text
    amount = float(number.group(0).replace(",", ""))
    lowered = text.lower()
    symbol = "$" if ("$" in text or "usd" in lowered or "dollar" in lowered) else CURRENCY_SYMBOL
    return f"{symbol}{amount:,.0f}" if amount.is_integer() else f"{symbol}{amount:,.2f}"


def normalise_date(text: str) -> str:
    """'5th of December, 2026' -> '05 Dec 2026'. Relative dates are kept as written."""
    cleaned = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bof\b|,", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(sept)\b", "sep", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(?<=[A-Za-z])\.", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    for fmt in DATE_FORMATS:
        has_year = "%Y" in fmt or "%y" in fmt
        try:
            # A dummy leap year is added when no year is given (allows "29 Feb").
            parsed = datetime.strptime(cleaned if has_year else f"{cleaned} 2000",
                                       fmt if has_year else f"{fmt} %Y")
        except ValueError:
            continue
        return parsed.strftime("%d %b %Y" if has_year else "%d %b")
    return text.strip().lower()
