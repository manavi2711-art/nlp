"""
Sentiment analysis (positive / negative / neutral).

Uses the same TF-IDF + linear classifier approach as intent classification,
trained on data/sentiment.csv. Two simple rules make it more conservative:
  * a message with no known words is neutral;
  * a positive or negative prediction with low confidence is treated as
    neutral, so the bot does not apologise or thank the user by mistake.

The result is used by the response generator to adjust the tone of the reply.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

from src.config import SENTIMENT_CONFIDENCE_THRESHOLD, SENTIMENT_MODEL_PATH
from src.text_classifier import TfidfTextClassifier

NEUTRAL = "neutral"


@dataclass
class SentimentResult:
    label: str                   # positive / negative / neutral
    confidence: float            # probability of the predicted label
    scores: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
        }


class SentimentAnalyzer:
    def __init__(self, model: TfidfTextClassifier, threshold: float = SENTIMENT_CONFIDENCE_THRESHOLD):
        self.model = model
        self.threshold = threshold

    @classmethod
    def load(cls, path: Path = SENTIMENT_MODEL_PATH, threshold: float = SENTIMENT_CONFIDENCE_THRESHOLD) -> "SentimentAnalyzer":
        return cls(TfidfTextClassifier.load(path), threshold)

    def predict(self, processed_text: str) -> SentimentResult:
        if not processed_text.strip() or self.model.count_known_terms(processed_text) == 0:
            return SentimentResult(NEUTRAL, 1.0, {})

        ranked = self.model.predict_proba(processed_text)
        scores = dict(ranked)
        label, confidence = ranked[0]
        if label != NEUTRAL and confidence < self.threshold:
            label, confidence = NEUTRAL, scores.get(NEUTRAL, 0.0)
        return SentimentResult(label, confidence, scores)
