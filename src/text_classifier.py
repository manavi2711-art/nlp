"""
Generic TF-IDF + linear classifier.

Both the intent classifier and the sentiment analyser are "bag of words"
text classifiers, so they share this class:

    processed text --TF-IDF--> sparse vector --classifier--> class probabilities

Supported algorithms:
    * "logistic_regression"  (sklearn LogisticRegression)
    * "naive_bayes"          (sklearn MultinomialNB)

Note: input text must already be preprocessed with TextPreprocessor.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.config import NGRAM_RANGE, RANDOM_STATE

ALGORITHMS = {
    "logistic_regression": "Logistic Regression",
    "naive_bayes": "Multinomial Naive Bayes",
}


def build_pipeline(algorithm: str = "logistic_regression", ngram_range=NGRAM_RANGE) -> Pipeline:
    """Create an (untrained) TF-IDF -> classifier pipeline."""
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,  # (1, 1) = single words; see config.NGRAM_RANGE
        sublinear_tf=True,        # use 1 + log(tf) to dampen repeated words
        min_df=1,
    )
    if algorithm == "logistic_regression":
        classifier = LogisticRegression(
            C=10.0,                   # weaker regularisation suits short texts
            max_iter=2000,
            class_weight="balanced",  # greeting/goodbye classes are smaller
            random_state=RANDOM_STATE,
        )
    elif algorithm == "naive_bayes":
        classifier = MultinomialNB(alpha=1.0)  # Laplace smoothing
    else:
        raise ValueError(f"Unknown algorithm '{algorithm}'. Choose from {list(ALGORITHMS)}")
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


class TfidfTextClassifier:
    """Thin wrapper around a scikit-learn pipeline with save/load helpers."""

    def __init__(self, algorithm: str = "logistic_regression", pipeline: Optional[Pipeline] = None):
        self.algorithm = algorithm
        self.pipeline = pipeline if pipeline is not None else build_pipeline(algorithm)
        self.metadata: dict = {}

    @property
    def labels(self) -> List[str]:
        return list(self.pipeline.classes_)

    def fit(self, texts: Iterable[str], labels: Iterable[str]) -> "TfidfTextClassifier":
        self.pipeline.fit(list(texts), list(labels))
        return self

    def predict(self, texts: Iterable[str]) -> List[str]:
        return list(self.pipeline.predict(list(texts)))

    def predict_proba(self, text: str) -> List[Tuple[str, float]]:
        """Return [(label, probability), ...] sorted from most to least likely."""
        probabilities = self.pipeline.predict_proba([text])[0]
        ranked = sorted(zip(self.pipeline.classes_, probabilities), key=lambda p: p[1], reverse=True)
        return [(str(label), float(prob)) for label, prob in ranked]

    def count_known_terms(self, text: str) -> int:
        """Number of TF-IDF features (words / word pairs) of `text` seen in training.

        Zero means the model knows none of the words, so any prediction is a guess.
        """
        return int(self.pipeline.named_steps["tfidf"].transform([text]).nnz)

    # ------------------------------------------------------------- persistence
    def save(self, path: Path, metadata: Optional[dict] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata = metadata or self.metadata
        joblib.dump({"algorithm": self.algorithm, "pipeline": self.pipeline, "metadata": self.metadata}, path)

    @classmethod
    def load(cls, path: Path) -> "TfidfTextClassifier":
        bundle = joblib.load(path)
        model = cls(bundle["algorithm"], pipeline=bundle["pipeline"])
        model.metadata = bundle.get("metadata", {})
        return model
