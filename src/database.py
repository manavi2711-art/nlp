"""
SQLite storage for chat logs and support tickets.

* chat_logs - one row per customer message with the NLP analysis, used by the
              analytics dashboard.
* tickets   - escalations to a human agent (requested by the customer, raised
              automatically after repeated negative / misunderstood messages,
              or opened for delivery investigations).
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from src.config import DATABASE_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_logs (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id           TEXT,
    timestamp            TEXT,
    user_message         TEXT,
    processed_text       TEXT,
    predicted_intent     TEXT,
    intent_confidence    REAL,
    final_intent         TEXT,
    sentiment            TEXT,
    sentiment_confidence REAL,
    entities             TEXT,
    action               TEXT,
    faq_id               TEXT,
    faq_score            REAL,
    bot_response         TEXT,
    ticket_id            TEXT
);
CREATE TABLE IF NOT EXISTS tickets (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id     TEXT,
    session_id    TEXT,
    created_at    TEXT,
    reason        TEXT,
    intent        TEXT,
    order_id      TEXT,
    sentiment     TEXT,
    last_message  TEXT,
    status        TEXT DEFAULT 'Open'
);
"""


class SupportDatabase:
    def __init__(self, path: Path = DATABASE_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        """Open a connection, commit on success and always close it."""
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _now() -> str:
        return datetime.now().isoformat(timespec="seconds")

    # ------------------------------------------------------------- writes
    def log_interaction(self, session_id: str, user_message: str, bot_response: str, analysis: dict) -> None:
        intent = analysis.get("intent", {})
        sentiment = analysis.get("sentiment", {})
        faq = analysis.get("faq_match") or {}
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO chat_logs (session_id, timestamp, user_message, processed_text,
                       predicted_intent, intent_confidence, final_intent, sentiment,
                       sentiment_confidence, entities, action, faq_id, faq_score, bot_response, ticket_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    session_id, self._now(), user_message,
                    analysis.get("preprocessing", {}).get("processed_text", ""),
                    intent.get("predicted_intent"), intent.get("confidence"),
                    analysis.get("final_intent"), sentiment.get("label"), sentiment.get("confidence"),
                    json.dumps(analysis.get("entities", [])), analysis.get("action"),
                    faq.get("faq_id"), faq.get("score"), bot_response, analysis.get("ticket_id"),
                ),
            )

    def create_ticket(self, session_id: str, reason: str, intent: Optional[str] = None,
                      order_id: Optional[str] = None, sentiment: Optional[str] = None,
                      last_message: str = "") -> str:
        """Insert a ticket and return its ID, e.g. 'TKT1003'."""
        with self._connect() as conn:
            cursor = conn.execute(
                """INSERT INTO tickets (session_id, created_at, reason, intent, order_id, sentiment, last_message)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (session_id, self._now(), reason, intent, order_id, sentiment, last_message),
            )
            ticket_id = f"TKT{1000 + cursor.lastrowid}"
            conn.execute("UPDATE tickets SET ticket_id = ? WHERE id = ?", (ticket_id, cursor.lastrowid))
        return ticket_id

    # ------------------------------------------------------------- reads
    def fetch_logs(self) -> List[dict]:
        with self._connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM chat_logs ORDER BY id DESC")]

    def fetch_tickets(self) -> List[dict]:
        with self._connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM tickets ORDER BY id DESC")]

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chat_logs")
            conn.execute("DELETE FROM tickets")
