"""
Intent classification.

Predicts what the customer wants (order status, refund, ...) from the
preprocessed message, using a trained TF-IDF + Logistic Regression /
Naive Bayes model (see src/training.py).

Unknown queries are handled in two ways:
  1. If none of the message's words were seen during training, the intent is
     "unknown" (the model would only be guessing).
  2. If the highest class probability is below INTENT_CONFIDENCE_THRESHOLD,
     the intent is "unknown".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

from src.config import INTENT_CONFIDENCE_THRESHOLD, INTENT_MODEL_PATH, UNKNOWN_INTENT
from src.text_classifier import TfidfTextClassifier


@dataclass
class IntentPrediction:
    intent: str                 # final intent ("unknown" if rejected)
    predicted_intent: str       # the model's top-1 class, before the threshold
    confidence: float           # probability of the top-1 class
    is_confident: bool          # confidence >= threshold and words were known
    top_intents: List[Tuple[str, float]] = field(default_factory=list)
    known_terms: int = 0

    def to_dict(self) -> dict:
        return {
            "intent": self.intent,
            "predicted_intent": self.predicted_intent,
            "confidence": round(self.confidence, 4),
            "is_confident": self.is_confident,
            "top_intents": [(label, round(p, 4)) for label, p in self.top_intents],
            "known_terms": self.known_terms,
        }


class IntentClassifier:
    def __init__(self, model: TfidfTextClassifier, threshold: float = INTENT_CONFIDENCE_THRESHOLD):
        self.model = model
        self.threshold = threshold

    @classmethod
    def load(cls, path: Path = INTENT_MODEL_PATH, threshold: float = INTENT_CONFIDENCE_THRESHOLD) -> "IntentClassifier":
        return cls(TfidfTextClassifier.load(path), threshold)

    @property
    def intents(self) -> List[str]:
        return self.model.labels

    def predict(self, processed_text: str, top_k: int = 3) -> IntentPrediction:
        known_terms = self.model.count_known_terms(processed_text) if processed_text.strip() else 0
        if known_terms == 0:
            return IntentPrediction(UNKNOWN_INTENT, UNKNOWN_INTENT, 0.0, False, [], 0)

        ranked = self.model.predict_proba(processed_text)
        best_intent, confidence = ranked[0]
        is_confident = confidence >= self.threshold
        return IntentPrediction(
            intent=best_intent if is_confident else UNKNOWN_INTENT,
            predicted_intent=best_intent,
            confidence=confidence,
            is_confident=is_confident,
            top_intents=ranked[:top_k],
            known_terms=known_terms,
        )
