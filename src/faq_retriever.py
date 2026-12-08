"""
FAQ retrieval with TF-IDF and cosine similarity.

Each FAQ entry (data/faq.json) is turned into a TF-IDF vector built from its
question and keywords. A customer query is vectorised the same way and
compared with every FAQ using cosine similarity:

    similarity(q, d) = (q . d) / (|q| * |d|)        (0 = unrelated, 1 = identical)

Retrieval is intent-guided: FAQs with the predicted intent are searched first
(minimum similarity FAQ_SIMILARITY_THRESHOLD), then all FAQs with a stricter
minimum (FAQ_CROSS_INTENT_THRESHOLD). If nothing is similar enough, no answer
is returned and the chatbot uses a fallback reply instead of guessing.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import FAQ_CROSS_INTENT_THRESHOLD, FAQ_NGRAM_RANGE, FAQ_PATH, FAQ_SIMILARITY_THRESHOLD
from src.preprocessing import TextPreprocessor


@dataclass
class FAQMatch:
    faq_id: str
    question: str
    answer: str
    intent: str
    category: str
    score: float

    def to_dict(self) -> dict:
        return {
            "faq_id": self.faq_id,
            "question": self.question,
            "intent": self.intent,
            "score": round(self.score, 4),
        }


class FAQRetriever:
    def __init__(self, faq_entries: List[dict], preprocessor: TextPreprocessor,
                 threshold: float = FAQ_SIMILARITY_THRESHOLD):
        if not faq_entries:
            raise ValueError("The FAQ dataset is empty.")
        self.entries = faq_entries
        self.preprocessor = preprocessor
        self.threshold = threshold

        documents = [
            preprocessor.preprocess(entry["question"] + " " + " ".join(entry.get("keywords", [])))
            for entry in faq_entries
        ]
        self.vectorizer = TfidfVectorizer(ngram_range=FAQ_NGRAM_RANGE, sublinear_tf=True)
        self.faq_matrix = self.vectorizer.fit_transform(documents)

    @classmethod
    def from_json(cls, preprocessor: TextPreprocessor, path: Path = FAQ_PATH,
                  threshold: float = FAQ_SIMILARITY_THRESHOLD) -> "FAQRetriever":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f), preprocessor, threshold)

    def search(self, processed_query: str, intent: Optional[str] = None, top_k: int = 3) -> List[FAQMatch]:
        """Return the top_k most similar FAQs (optionally only those of `intent`)."""
        query_vector = self.vectorizer.transform([processed_query])
        if query_vector.nnz == 0:  # no word in common with any FAQ
            return []
        scores = cosine_similarity(query_vector, self.faq_matrix).ravel()

        candidates = [i for i, e in enumerate(self.entries) if intent is None or e["intent"] == intent]
        candidates.sort(key=lambda i: scores[i], reverse=True)
        return [self._to_match(i, scores[i]) for i in candidates[:top_k] if scores[i] > 0]

    def best_match(self, processed_query: str, intent: Optional[str] = None,
                   threshold: Optional[float] = None, search_all: bool = True) -> Optional[FAQMatch]:
        """Best FAQ above the threshold, preferring FAQs of the predicted intent.

        threshold  - minimum score for FAQs of `intent` (default FAQ_SIMILARITY_THRESHOLD)
        search_all - if nothing matches, also search FAQs of all intents, which
                     must reach max(threshold, FAQ_CROSS_INTENT_THRESHOLD)
        """
        threshold = self.threshold if threshold is None else threshold
        steps = []
        if intent:
            steps.append((intent, threshold))
        if search_all or not intent:
            steps.append((None, max(threshold, FAQ_CROSS_INTENT_THRESHOLD)))
        for intent_filter, minimum in steps:
            results = self.search(processed_query, intent_filter, top_k=1)
            if results and results[0].score >= minimum:
                return results[0]
        return None

    def _to_match(self, index: int, score: float) -> FAQMatch:
        entry = self.entries[index]
        return FAQMatch(entry["id"], entry["question"], entry["answer"], entry["intent"],
                        entry.get("category", ""), float(score))
