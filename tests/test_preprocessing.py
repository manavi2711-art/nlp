from src.preprocessing import TextPreprocessor

pre = TextPreprocessor()


def test_clean_lowercases_and_removes_punctuation_numbers_and_ids():
    assert pre.clean("WHERE is my ORDER ORD1024?!! Paid Rs.500") == "where is my order paid rs"


def test_contractions_are_expanded_and_negations_kept():
    result = pre.process("I'm not happy, it didn't work")
    assert "not" in result.lemmas
    assert "happy" in result.lemmas


def test_question_words_are_kept_but_stopwords_removed():
    assert pre.preprocess("Where is my order?") == "where order"


def test_lemmatization_reduces_words_to_base_form():
    assert pre.preprocess("cancelled orders shipped") == "cancel order ship"


def test_urls_and_emails_are_removed():
    assert pre.preprocess("email priya@example.com or visit https://example.com") == "email visit"


def test_empty_text_gives_empty_result():
    result = pre.process("")
    assert result.processed_text == ""
    assert result.tokens == []


def test_original_text_is_preserved():
    assert pre.process("Track ORD1024!").original == "Track ORD1024!"
