import pytest


@pytest.mark.parametrize("text, expected", [
    ("Where is my order?", "order_status"),
    ("Please cancel my order", "order_cancellation"),
    ("When will I get my refund?", "refund_request"),
    ("My payment failed but money was deducted", "payment_issues"),
    ("Is the smart watch waterproof?", "product_information"),
    ("My package was marked delivered but I never got it", "delivery_issues"),
    ("I want to return the shoes, they don't fit", "return_request"),
    ("I forgot my password", "account_issues"),
    ("Hello there", "greeting"),
    ("Do you ship internationally?", "general_enquiry"),
    ("Thanks a lot, bye", "goodbye"),
    ("Connect me to a human agent", "human_agent"),
])
def test_intent_classifier_on_clear_examples(engine, text, expected):
    processed = engine.preprocessor.preprocess(text)
    assert engine.intent_classifier.predict(processed).intent == expected


def test_unknown_words_give_unknown_intent(engine):
    prediction = engine.intent_classifier.predict(engine.preprocessor.preprocess("Sing a song for me"))
    assert prediction.intent == "unknown"
    assert prediction.confidence == 0.0


@pytest.mark.parametrize("text, expected", [
    ("Thank you so much, excellent service!", "positive"),
    ("This is the worst service ever, I am so angry", "negative"),
    ("What are your working hours?", "neutral"),
])
def test_sentiment_on_clear_examples(engine, text, expected):
    assert engine.sentiment_analyzer.predict(engine.preprocessor.preprocess(text)).label == expected


def test_faq_retrieval_finds_matching_question(engine):
    match = engine.faq_retriever.best_match(engine.preprocessor.preprocess("how many days for a refund"),
                                            "refund_request")
    assert match is not None and match.faq_id == "FAQ010"
    assert 0 < match.score <= 1


def test_faq_retrieval_rejects_unrelated_query(engine):
    assert engine.faq_retriever.best_match(engine.preprocessor.preprocess("capital of France")) is None
