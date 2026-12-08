"""
Conversation management (multi-turn dialogue state).

The bot remembers, for the current session:
* the chat history (shown in the UI);
* a *pending request* - e.g. the customer asked "Where is my order?" and the
  bot is now waiting for the order ID (a simple slot-filling approach), or
  the bot asked "Do you want to cancel order ORD1024?" and waits for yes/no;
* the last order ID mentioned, so "cancel it" can refer to an earlier order;
* streaks of negative messages / misunderstood messages, used to hand the
  conversation over to a human agent.

Example:
    Customer: Where is my order?      -> intent order_status, no order ID
    Bot:      Please provide your order ID.          (pending = order_status)
    Customer: ORD1024                 -> order ID fills the pending request
    Bot:      Your order ORD1024 has been shipped ...
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import List, Optional

from src.config import FALLBACK_STREAK_LIMIT, NEGATIVE_STREAK_LIMIT


@dataclass
class Message:
    role: str                      # "user" or "assistant"
    text: str
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))
    analysis: Optional[dict] = None


@dataclass
class ConversationState:
    pending_intent: Optional[str] = None   # request waiting for a slot value
    awaiting_slot: Optional[str] = None    # "order_id" or "confirmation" (yes/no)
    candidate_order_id: Optional[str] = None  # order to confirm before cancel/return
    slot_attempts: int = 0                 # failed attempts to provide the slot
    last_intent: Optional[str] = None
    last_order_id: Optional[str] = None
    negative_streak: int = 0
    fallback_streak: int = 0
    turn_count: int = 0


class ConversationManager:
    def __init__(self):
        self.state = ConversationState()
        self.history: List[Message] = []

    # ------------------------------------------------------------- history
    def add_message(self, role: str, text: str, analysis: Optional[dict] = None) -> None:
        self.history.append(Message(role, text, analysis=analysis))
        if role == "user":
            self.state.turn_count += 1

    # ------------------------------------------------------------- slot filling
    def is_awaiting(self, slot: str) -> bool:
        return self.state.awaiting_slot == slot

    def request_slot(self, intent: str, slot: str = "order_id", candidate_order_id: Optional[str] = None) -> int:
        """Ask for a slot. Returns how many times it has already been asked and not given."""
        if self.state.awaiting_slot == slot and self.state.pending_intent == intent:
            self.state.slot_attempts += 1
        else:
            self.state.pending_intent, self.state.awaiting_slot, self.state.slot_attempts = intent, slot, 0
            self.state.candidate_order_id = candidate_order_id
        return self.state.slot_attempts

    def clear_pending(self) -> None:
        self.state.pending_intent = None
        self.state.awaiting_slot = None
        self.state.candidate_order_id = None
        self.state.slot_attempts = 0

    # ------------------------------------------------------------- escalation
    def update_streaks(self, sentiment: str, was_fallback: bool) -> None:
        self.state.negative_streak = self.state.negative_streak + 1 if sentiment == "negative" else 0
        self.state.fallback_streak = self.state.fallback_streak + 1 if was_fallback else 0

    def escalation_reason(self) -> Optional[str]:
        if self.state.negative_streak >= NEGATIVE_STREAK_LIMIT:
            return f"Customer was unhappy for {self.state.negative_streak} messages in a row"
        if self.state.fallback_streak >= FALLBACK_STREAK_LIMIT:
            return f"Bot could not understand {self.state.fallback_streak} messages in a row"
        return None

    def reset_streaks(self) -> None:
        self.state.negative_streak = 0
        self.state.fallback_streak = 0

    # ------------------------------------------------------------- misc
    def reset(self) -> None:
        self.state = ConversationState()
        self.history = []

    def snapshot(self) -> dict:
        return asdict(self.state)
