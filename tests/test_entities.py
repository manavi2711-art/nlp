import pytest

from src.entity_extractor import EntityExtractor, normalise_date, normalise_money
from src.knowledge_base import ProductCatalog

extractor = EntityExtractor(ProductCatalog.from_json().products)


def values(text, label, **kwargs):
    return [e.value for e in extractor.extract(text, **kwargs) if e.label == label]


@pytest.mark.parametrize("text", ["Track ORD1024", "track ord-1024", "my order id is 1024", "order #1024"])
def test_order_id_formats(text):
    assert values(text, "ORDER_ID") == ["ORD1024"]


def test_bare_number_is_order_id_only_when_bot_expects_one():
    assert values("1024", "ORDER_ID") == []
    assert values("1024", "ORDER_ID", expecting_order_id=True) == ["ORD1024"]


def test_money_is_not_mistaken_for_order_id():
    assert values("I paid Rs 1500", "ORDER_ID", expecting_order_id=True) == []
    assert values("I paid Rs 1500", "MONEY") == ["₹1,500"]


def test_email_and_phone():
    text = "Mail priya.s@example.com or call +91 98765 43210"
    assert values(text, "EMAIL") == ["priya.s@example.com"]
    assert values(text, "PHONE") == ["9876543210"]


def test_product_names_and_aliases_are_case_insensitive():
    assert values("Is the BLUETOOTH SPEAKER waterproof?", "PRODUCT") == ["Bluetooth Speaker"]
    assert values("price of the smartwatch and earbuds", "PRODUCT") == ["Smart Watch", "Wireless Earbuds"]


def test_dates():
    assert values("ordered on 5th December 2026", "DATE") == ["05 Dec 2026"]
    assert values("delivered on 03/12/2026", "DATE") == ["03 Dec 2026"]
    assert "yesterday" in values("I ordered it yesterday", "DATE")


def test_normalisation_helpers():
    assert normalise_money("Rs. 1,299") == "₹1,299"
    assert normalise_money("$20.5") == "$20.50"
    assert normalise_date("Dec 5th") == "05 Dec"
