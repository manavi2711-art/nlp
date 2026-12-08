"""
Text preprocessing using NLTK.

Pipeline applied to every customer message (and to every training sentence):

    raw text
      -> lowercase
      -> expand contractions        ("don't"  -> "do not")
      -> remove URLs, e-mails, numbers / IDs and punctuation
      -> tokenize                   (nltk.word_tokenize)
      -> remove stopwords           (domain-aware list, see KEEP_WORDS)
      -> lemmatize                  (WordNet lemmatizer)
    processed text  e.g. "Where's my ORDER?? It's late!!" -> "where order late"

The original message is always kept so it can be displayed and used for
entity extraction (order IDs, e-mails and amounts are removed here on purpose).
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterable, List

import nltk

# NLTK resources used by this module: {package name: resource path}
NLTK_RESOURCES = {
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
}

# Standard stopword lists remove words that matter for this task:
#  * negations change sentiment ("happy" vs "not happy")
#  * question words help identify intent ("where is my order" -> order status)
KEEP_WORDS = {
    "not", "no", "nor", "never",
    "where", "when", "what", "why", "how", "which", "who",
    "out", "off", "again", "before", "after", "very", "too", "more", "only",
}

# Used only if the NLTK stopword corpus cannot be downloaded.
FALLBACK_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "you", "your", "yours",
    "he", "him", "his", "she", "her", "it", "its", "they", "them", "their",
    "this", "that", "these", "those", "am", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "between", "into", "through",
    "during", "above", "below", "to", "from", "up", "down", "in", "on",
    "over", "under", "then", "once", "here", "there", "all", "any", "both",
    "each", "few", "most", "other", "some", "such", "own", "same", "so",
    "than", "s", "t", "can", "will", "just", "should", "now", "would",
    "could", "shall", "may", "might", "must", "also", "ll", "ve", "re", "d", "m",
}

CONTRACTIONS = [
    (r"won['’]t", "will not"),
    (r"can['’]t", "can not"),
    (r"n['’]t\b", " not"),
    (r"['’]re\b", " are"),
    (r"['’]s\b", " is"),
    (r"['’]d\b", " would"),
    (r"['’]ll\b", " will"),
    (r"['’]ve\b", " have"),
    (r"['’]m\b", " am"),
]

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
EMAIL_PATTERN = re.compile(r"\S+@\S+\.\S+")
TOKEN_WITH_DIGIT_PATTERN = re.compile(r"\b\w*\d\w*\b")   # ORD1024, 500, 2nd ...
NON_LETTER_PATTERN = re.compile(r"[^a-z\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")


_resources_checked = False


def ensure_nltk_resources(quiet: bool = True) -> Dict[str, bool]:
    """Make sure the NLTK data packages are present, downloading if needed.

    Returns a dict {package: available}. Download failures are not fatal:
    the preprocessor falls back to simpler methods.
    """
    status = {}
    for package, path in NLTK_RESOURCES.items():
        try:
            nltk.data.find(path)
            status[package] = True
        except LookupError:
            try:
                status[package] = bool(nltk.download(package, quiet=quiet))
            except Exception:  # no internet connection, proxy, etc.
                status[package] = False
    return status


@dataclass
class ProcessedText:
    """All intermediate results of preprocessing (shown in the UI)."""

    original: str
    cleaned: str
    tokens: List[str] = field(default_factory=list)
    filtered_tokens: List[str] = field(default_factory=list)
    lemmas: List[str] = field(default_factory=list)

    @property
    def processed_text(self) -> str:
        return " ".join(self.lemmas)

    def to_dict(self) -> dict:
        return {
            "original": self.original,
            "cleaned": self.cleaned,
            "tokens": self.tokens,
            "after_stopword_removal": self.filtered_tokens,
            "lemmas": self.lemmas,
            "processed_text": self.processed_text,
        }


class TextPreprocessor:
    """Cleans, tokenizes, filters and lemmatizes text."""

    def __init__(self, remove_stopwords: bool = True, lemmatize: bool = True):
        global _resources_checked
        if not _resources_checked:
            ensure_nltk_resources()
            _resources_checked = True

        self.remove_stopwords_enabled = remove_stopwords
        self.lemmatize_enabled = lemmatize
        self.stopwords = self._load_stopwords()
        self._lemmatizer = self._load_lemmatizer()
        self._use_nltk_tokenizer = True

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _load_stopwords() -> set:
        try:
            from nltk.corpus import stopwords

            words = set(stopwords.words("english"))
        except LookupError:
            warnings.warn("NLTK stopwords not available - using built-in list.")
            words = set(FALLBACK_STOPWORDS)
        # Also drop the apostrophe-free forms produced by contraction expansion.
        words |= {"nt", "ll", "ve", "re", "d", "m", "s", "t"}
        return words - KEEP_WORDS

    @staticmethod
    def _load_lemmatizer():
        try:
            from nltk.stem import WordNetLemmatizer

            lemmatizer = WordNetLemmatizer()
            lemmatizer.lemmatize("tests")  # triggers loading of WordNet
            return lemmatizer
        except LookupError:
            warnings.warn("WordNet not available - lemmatization disabled.")
            return None

    # ------------------------------------------------------------ pipeline steps
    @staticmethod
    def clean(text: str) -> str:
        """Lowercase and remove everything except letters and spaces."""
        text = text.lower()
        for pattern, replacement in CONTRACTIONS:
            text = re.sub(pattern, replacement, text)
        text = URL_PATTERN.sub(" ", text)
        text = EMAIL_PATTERN.sub(" ", text)
        text = TOKEN_WITH_DIGIT_PATTERN.sub(" ", text)  # IDs, prices, dates
        text = text.replace("-", " ")
        text = NON_LETTER_PATTERN.sub(" ", text)          # punctuation, emojis
        return WHITESPACE_PATTERN.sub(" ", text).strip()

    def tokenize(self, text: str) -> List[str]:
        """Split text into word tokens using NLTK's word tokenizer."""
        if self._use_nltk_tokenizer:
            try:
                return nltk.word_tokenize(text)
            except LookupError:
                warnings.warn("NLTK punkt not available - using whitespace tokenizer.")
                self._use_nltk_tokenizer = False
        return text.split()

    def remove_stopwords(self, tokens: Iterable[str]) -> List[str]:
        """Drop stopwords and single-letter tokens."""
        return [t for t in tokens if t not in self.stopwords and len(t) > 1]

    def lemmatize(self, tokens: Iterable[str]) -> List[str]:
        """Reduce each word to its dictionary form (cancelled -> cancel)."""
        if self._lemmatizer is None:
            return list(tokens)
        return [_lemmatize_word(self._lemmatizer, t) for t in tokens]

    # --------------------------------------------------------------- public API
    def process(self, text: str) -> ProcessedText:
        """Run the full pipeline and keep every intermediate step."""
        original = text or ""
        cleaned = self.clean(original)
        tokens = self.tokenize(cleaned)
        filtered = self.remove_stopwords(tokens) if self.remove_stopwords_enabled else tokens
        lemmas = self.lemmatize(filtered) if self.lemmatize_enabled else filtered
        return ProcessedText(original, cleaned, tokens, filtered, lemmas)

    def preprocess(self, text: str) -> str:
        """Return only the final processed string (used for ML models)."""
        return self.process(text).processed_text

    def preprocess_many(self, texts: Iterable[str]) -> List[str]:
        return [self.preprocess(t) for t in texts]


@lru_cache(maxsize=20000)
def _lemmatize_word(lemmatizer, word: str) -> str:
    """Lemmatize as a verb first (shipped -> ship), then as a noun (orders -> order)."""
    as_verb = lemmatizer.lemmatize(word, pos="v")
    lemma = as_verb if as_verb != word else lemmatizer.lemmatize(word, pos="n")
    return lemma if len(lemma) > 1 else word  # e.g. keep "rs" instead of "r"
