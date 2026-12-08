"""
The chatbot: connects all NLP components into one pipeline.

For every customer message:
  1. Preprocess the text (NLTK)                          -> preprocessing.py
  2. Extract entities (regex rules + spaCy)              -> entity_extractor.py
  3. Classify the intent (TF-IDF + Logistic Regression)  -> intent_classifier.py
  4. Analyse the sentiment (TF-IDF + Logistic Regression)-> sentiment_analyzer.py
  5. Decide what to do, using the conversation state     -> conversation_manager.py
       * complete a pending request (e.g. the order ID the bot asked for)
       * look up an order or a product                   -> knowledge_base.py
       * retrieve an FAQ answer (TF-IDF + cosine)        -> faq_retriever.py
       * ask for missing information
       * fall back, or hand over to a human agent
  6. Generate the reply and adjust its tone              -> response_generator.py
  7. Log the turn to SQLite                              -> database.py
"""
from __future__ import annotations

import random
import re
import uuid
from dataclasses import dataclass, field
from typing import Optional

from src import config
from src.conversation_manager import ConversationManager
from src.database import SupportDatabase
from src.entity_extractor import Entities, EntityExtractor
from src.faq_retriever import FAQMatch, FAQRetriever
from src.intent_classifier import IntentClassifier, IntentPrediction
from src.knowledge_base import TICKET_OUTCOMES, OrderDatabase, ProductCatalog
from src.preprocessing import ProcessedText, TextPreprocessor
from src.response_generator import ResponseGenerator
from src.sentiment_analyzer import SentimentAnalyzer, SentimentResult

UNKNOWN = config.UNKNOWN_INTENT
# Order requests that only *read* data. For these the bot may reuse the last
# order ID from the conversation; cancellations and returns always need the
# customer to confirm the order ID.
READ_ONLY_ORDER_INTENTS = {"order_status", "refund_request", "delivery_issues"}

YES_WORDS = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm", "confirmed", "correct", "right", "proceed"}
NO_WORDS = {"no", "nope", "nah", "not", "dont", "different", "another", "wrong"}


def yes_or_no(text: str) -> Optional[str]:
    """Very small rule-based reader for confirmation replies."""
    words = set(re.findall(r"[a-z]+", text.lower().replace("n't", " not")))
    if words & NO_WORDS:
        return "no"
    if words & YES_WORDS or "go ahead" in text.lower():
        return "yes"
    return None


class NLPEngine:
    """Trained models and knowledge resources, loaded once and shared by all chat sessions."""

    def __init__(self, preprocessor: TextPreprocessor, intent_classifier: IntentClassifier,
                 sentiment_analyzer: SentimentAnalyzer, faq_retriever: FAQRetriever,
                 entity_extractor: EntityExtractor, product_catalog: ProductCatalog):
        self.preprocessor = preprocessor
        self.intent_classifier = intent_classifier
        self.sentiment_analyzer = sentiment_analyzer
        self.faq_retriever = faq_retriever
        self.entity_extractor = entity_extractor
        self.product_catalog = product_catalog

    @staticmethod
    def models_exist() -> bool:
        return config.INTENT_MODEL_PATH.exists() and config.SENTIMENT_MODEL_PATH.exists()

    @classmethod
    def load(cls, auto_train: bool = True, verbose: bool = False) -> "NLPEngine":
        """Load the saved models, training them first if they are missing or unreadable."""
        from src.training import train_all  # imported here: only needed when training

        preprocessor = TextPreprocessor()
        if auto_train and not cls.models_exist():
            train_all(verbose=verbose)
        try:
            intent_classifier = IntentClassifier.load()
            sentiment_analyzer = SentimentAnalyzer.load()
        except Exception:
            # e.g. models saved with a different scikit-learn version
            if not auto_train:
                raise
            train_all(verbose=verbose)
            intent_classifier = IntentClassifier.load()
            sentiment_analyzer = SentimentAnalyzer.load()

        catalog = ProductCatalog.from_json()
        return cls(preprocessor, intent_classifier, sentiment_analyzer,
                   FAQRetriever.from_json(preprocessor), EntityExtractor(catalog.products), catalog)


@dataclass
class BotReply:
    text: str
    analysis: dict
    action: str


@dataclass
class Turn:
    """Everything the bot works out about one customer message."""

    text: str
    processed: ProcessedText
    entities: Entities
    intent: IntentPrediction
    sentiment: SentimentResult
    final_intent: str = UNKNOWN
    action: str = ""
    faq_match: Optional[FAQMatch] = None
    order_outcome: Optional[str] = None
    ticket_id: Optional[str] = None
    extra: dict = field(default_factory=dict)


class CustomerSupportBot:
    def __init__(self, engine: Optional[NLPEngine] = None, database: Optional[SupportDatabase] = None,
                 session_id: Optional[str] = None, seed: Optional[int] = None):
        self.engine = engine or NLPEngine.load()
        self.database = database or SupportDatabase()
        self.session_id = session_id or uuid.uuid4().hex[:8]
        self.responses = ResponseGenerator.from_json(rng=random.Random(seed))
        self.orders = OrderDatabase.from_json()   # per-session copy of the sample orders
        self.conversation = ConversationManager()

    def reset(self) -> None:
        """Start a fresh conversation (new session, original order data)."""
        self.session_id = uuid.uuid4().hex[:8]
        self.orders = OrderDatabase.from_json()
        self.conversation.reset()

    # ================================================================ main entry
    def respond(self, user_text: str) -> BotReply:
        text = (user_text or "").strip()
        if not text:
            return BotReply(self.responses.simple("empty_input"), {}, "empty_input")

        self.conversation.add_message("user", text)
        turn = self._analyse(text)

        reply = None
        if self.conversation.is_awaiting("order_id"):
            reply = self._continue_pending_request(turn)
        elif self.conversation.is_awaiting("confirmation"):
            reply = self._continue_confirmation(turn)
        if reply is None:
            reply = self._route(turn)
        reply = self._finalise(turn, reply)

        analysis = self._build_analysis(turn)
        self.conversation.add_message("assistant", reply, analysis)
        self.database.log_interaction(self.session_id, text, reply, analysis)
        return BotReply(reply, analysis, turn.action)

    # ================================================================ NLP analysis
    def _analyse(self, text: str) -> Turn:
        engine = self.engine
        processed = engine.preprocessor.process(text)
        expecting_order_id = self.conversation.state.awaiting_slot in ("order_id", "confirmation")
        entities = engine.entity_extractor.extract(text, expecting_order_id=expecting_order_id)
        intent = engine.intent_classifier.predict(processed.processed_text)
        sentiment = engine.sentiment_analyzer.predict(processed.processed_text)
        return Turn(text, processed, entities, intent, sentiment, final_intent=intent.intent)

    # ================================================================ dialogue logic
    def _continue_pending_request(self, turn: Turn) -> Optional[str]:
        """The bot asked for an order ID in the previous turn - handle the answer.

        Returns None if the customer changed the topic instead.
        """
        pending = self.conversation.state.pending_intent
        order_id = turn.entities.value("ORDER_ID")

        if order_id:
            # "ORD1024, and I want to cancel it" -> the new request wins.
            new_intent = turn.intent.intent
            intent = new_intent if (turn.intent.is_confident and new_intent in config.ORDER_INTENTS) else pending
            return self._handle_order(turn, intent, order_id)

        if turn.intent.is_confident and turn.intent.intent != pending:
            self.conversation.clear_pending()
            return None  # new topic: route the message normally

        turn.final_intent = pending
        attempts = self.conversation.request_slot(pending)
        if attempts >= config.MAX_ORDER_ID_ATTEMPTS:
            self.conversation.clear_pending()
            turn.action = "slot_give_up"
            return self.responses.simple("slot_give_up")
        turn.action = "reask_order_id"
        return self.responses.simple("invalid_order_id")

    def _continue_confirmation(self, turn: Turn) -> Optional[str]:
        """The bot asked "Do you want to cancel order X?" - handle yes / no / a new order ID."""
        state = self.conversation.state
        pending, candidate = state.pending_intent, state.candidate_order_id
        turn.final_intent = pending

        order_id = turn.entities.value("ORDER_ID")
        if order_id:
            return self._handle_order(turn, pending, order_id)
        # Checked before yes/no, so "ok, then I'd like to return it" is a new request.
        if turn.intent.is_confident and turn.intent.intent != pending:
            self.conversation.clear_pending()
            return None  # new topic
        answer = yes_or_no(turn.text)
        if answer == "yes":
            return self._handle_order(turn, pending, candidate)
        if answer == "no":
            self.conversation.clear_pending()
            self.conversation.request_slot(pending)  # now wait for the right order ID
            turn.action = "confirmation_declined"
            return self.responses.simple("confirm_declined")

        if self.conversation.request_slot(pending, "confirmation") >= config.MAX_ORDER_ID_ATTEMPTS:
            self.conversation.clear_pending()
            turn.action = "confirmation_give_up"
            return self.responses.simple("confirm_give_up")
        turn.action = "confirmation_reask"
        return self.responses.simple("confirm_reask", order_id=candidate)

    def _route(self, turn: Turn) -> str:
        intent = turn.intent.intent
        turn.final_intent = intent

        if intent == "greeting":
            turn.action = "greeting"
            return self.responses.simple("greeting")
        if intent == "goodbye":
            turn.action = "goodbye"
            self.conversation.clear_pending()
            return self.responses.simple("goodbye")
        if intent == "human_agent":
            return self._escalate(turn, "Customer asked for a human agent")
        if intent in config.ORDER_INTENTS:
            return self._handle_order_request(turn, intent)
        if intent == "product_information":
            return self._handle_product_question(turn)
        if intent == UNKNOWN:
            return self._handle_unknown(turn)
        return self._answer_from_faq(turn, intent)

    def _handle_order_request(self, turn: Turn, intent: str) -> str:
        """Order-related request: use the order ID if given, otherwise FAQ or ask for it."""
        order_id = turn.entities.value("ORDER_ID")
        if order_id:
            return self._handle_order(turn, intent, order_id)

        # A general question ("How long does a refund take?") can be answered from the FAQ.
        match = self.engine.faq_retriever.best_match(
            turn.processed.processed_text, intent, threshold=config.FAQ_STRONG_MATCH_THRESHOLD)
        if match:
            self.conversation.request_slot(intent)
            turn.action, turn.faq_match = "faq_answer", match
            return f"{match.answer}\n\n{self.responses.simple('offer_order_check')}"

        # Reuse the order discussed earlier: directly for read-only requests,
        # after a yes/no confirmation for cancellations and returns.
        last_order = self.conversation.state.last_order_id
        if last_order and intent in READ_ONLY_ORDER_INTENTS:
            note = self.responses.simple("using_previous_order", order_id=last_order)
            return self._handle_order(turn, intent, last_order, note)
        if last_order and self.orders.get(last_order):
            self.conversation.request_slot(intent, "confirmation", candidate_order_id=last_order)
            turn.action = "confirm_order"
            return self.responses.confirm_order(intent, self.orders.get(last_order))

        self.conversation.request_slot(intent)
        turn.action = "ask_order_id"
        return self.responses.ask_order_id(intent)

    def _handle_order(self, turn: Turn, intent: str, order_id: str, note: Optional[str] = None) -> str:
        """Look up the order and apply the business rule for the request."""
        turn.final_intent = intent
        order = self.orders.get(order_id)
        if order is None:
            turn.action = "order_not_found"
            reply = self.responses.simple("order_not_found", order_id=order_id)
            if self.conversation.request_slot(intent) >= config.MAX_ORDER_ID_ATTEMPTS:
                self.conversation.clear_pending()
                reply += " " + self.responses.simple("slot_give_up")
            return reply

        self.conversation.clear_pending()
        self.conversation.state.last_order_id = order["order_id"]
        outcome = self.orders.resolve(intent, order)
        turn.action, turn.order_outcome = "order_lookup", outcome
        if outcome in TICKET_OUTCOMES:
            turn.ticket_id = self._create_ticket(turn, TICKET_OUTCOMES[outcome], order["order_id"])
        reply = self.responses.order_response(intent, outcome, order, turn.ticket_id)
        return f"{note} {reply}" if note else reply

    def _handle_product_question(self, turn: Turn) -> str:
        product = self.engine.product_catalog.get(turn.entities.value("PRODUCT"))
        if product:
            turn.action = "product_lookup"
            return self.responses.product_response(product)
        match = self.engine.faq_retriever.best_match(
            turn.processed.processed_text, "product_information", search_all=False)
        if match:
            turn.action, turn.faq_match = "faq_answer", match
            return match.answer
        turn.action = "ask_product"
        return self.responses.product_choice(self.engine.product_catalog.names())

    def _handle_unknown(self, turn: Turn) -> str:
        """Intent not recognised with enough confidence - use entities, then the FAQ."""
        order_id = turn.entities.value("ORDER_ID")
        if order_id:  # e.g. the customer just typed "ORD1024"
            return self._handle_order(turn, "order_status", order_id)
        if turn.entities.value("PRODUCT"):
            turn.final_intent = "product_information"
            return self._handle_product_question(turn)
        # Search all FAQs (with the stricter cross-intent similarity threshold).
        return self._answer_from_faq(turn, None)

    def _answer_from_faq(self, turn: Turn, intent: Optional[str]) -> str:
        match = self.engine.faq_retriever.best_match(turn.processed.processed_text, intent)
        if match is None:
            turn.action = "fallback"
            return self.responses.simple("fallback")
        turn.action, turn.faq_match = "faq_answer", match
        if intent is None:
            turn.final_intent = match.intent
        return match.answer

    # ================================================================ escalation
    def _create_ticket(self, turn: Turn, reason: str, order_id: Optional[str] = None) -> str:
        return self.database.create_ticket(
            self.session_id, reason, intent=turn.final_intent,
            order_id=order_id or self.conversation.state.last_order_id,
            sentiment=turn.sentiment.label, last_message=turn.text)

    def _escalate(self, turn: Turn, reason: str) -> str:
        self.conversation.clear_pending()
        turn.action = "human_handoff"
        turn.ticket_id = self._create_ticket(turn, reason)
        return self.responses.escalation(turn.ticket_id)

    # ================================================================ final touches
    def _finalise(self, turn: Turn, reply: str) -> str:
        """Add entity notes, sentiment-based tone and automatic escalation."""
        notes = self.responses.entity_notes(turn.final_intent, turn.entities)
        if notes:
            reply += "\n\n" + " ".join(notes)

        conversation = self.conversation
        conversation.state.last_intent = turn.final_intent
        conversation.update_streaks(turn.sentiment.label, was_fallback=turn.action == "fallback")
        auto_reason = conversation.escalation_reason() if turn.ticket_id is None else None
        if auto_reason:
            turn.ticket_id = self._create_ticket(turn, auto_reason)
            turn.extra["auto_escalated"] = True
            reply += "\n\n" + self.responses.escalation(turn.ticket_id, automatic=True)
        if auto_reason or turn.action == "human_handoff":
            conversation.reset_streaks()  # a human now owns the conversation

        return self.responses.apply_sentiment(
            reply, turn.sentiment.label, turn.final_intent,
            add_prefix=turn.action != "fallback",
            offer_agent=turn.ticket_id is None,
        )

    def _build_analysis(self, turn: Turn) -> dict:
        return {
            "preprocessing": turn.processed.to_dict(),
            "intent": turn.intent.to_dict(),
            "final_intent": turn.final_intent,
            "sentiment": turn.sentiment.to_dict(),
            "entities": turn.entities.to_list(),
            "faq_match": turn.faq_match.to_dict() if turn.faq_match else None,
            "action": turn.action,
            "order_outcome": turn.order_outcome,
            "ticket_id": turn.ticket_id,
            "auto_escalated": turn.extra.get("auto_escalated", False),
            "state": self.conversation.snapshot(),
            "ner_backend": self.engine.entity_extractor.backend,
        }
