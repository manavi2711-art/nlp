"""Shared pytest fixtures. Run the tests from the project folder with:  pytest"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chatbot import CustomerSupportBot, NLPEngine  # noqa: E402
from src.database import SupportDatabase  # noqa: E402


@pytest.fixture(scope="session")
def engine():
    """Models are loaded once for all tests (trained first if missing)."""
    return NLPEngine.load(auto_train=True)


@pytest.fixture
def database(tmp_path):
    """A throw-away database so tests never touch logs/support_bot.db."""
    return SupportDatabase(tmp_path / "test.db")


@pytest.fixture
def bot(engine, database):
    return CustomerSupportBot(engine, database, seed=0)
