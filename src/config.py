"""
Central configuration for the project.

All file paths, model settings and decision thresholds live here so that
they can be tuned in one place (and explained in the project report).
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"

INTENT_DATA_PATH = DATA_DIR / "intents.csv"
SENTIMENT_DATA_PATH = DATA_DIR / "sentiment.csv"
OUT_OF_SCOPE_PATH = DATA_DIR / "out_of_scope.csv"
FAQ_PATH = DATA_DIR / "faq.json"
ORDERS_PATH = DATA_DIR / "orders.json"
PRODUCTS_PATH = DATA_DIR / "products.json"
TEMPLATES_PATH = DATA_DIR / "response_templates.json"

INTENT_MODEL_PATH = MODELS_DIR / "intent_model.joblib"
SENTIMENT_MODEL_PATH = MODELS_DIR / "sentiment_model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
DATABASE_PATH = LOGS_DIR / "support_bot.db"

# --------------------------------------------------------------------------
# Store details (used in responses and in the UI)
# --------------------------------------------------------------------------
STORE_NAME = "ShopEase"
SUPPORT_PHONE = "1800-123-4567"
CURRENCY_SYMBOL = "₹"  # Indian Rupee sign

# --------------------------------------------------------------------------
# Machine learning settings
# --------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20          # 80 % training data, 20 % testing data
CV_FOLDS = 5              # k for stratified k-fold cross-validation
# Word n-grams for the TF-IDF features of the two classifiers. Unigrams gave a
# higher cross-validated F1 than unigrams+bigrams on our dataset size.
NGRAM_RANGE = (1, 1)
# FAQ retrieval uses word pairs too, so "cancel order" matches more precisely.
FAQ_NGRAM_RANGE = (1, 2)

# --------------------------------------------------------------------------
# Decision thresholds (see reports/metrics.json for the threshold analysis)
# --------------------------------------------------------------------------
# Intent predictions below this probability are treated as "unknown".
INTENT_CONFIDENCE_THRESHOLD = 0.40
# Positive/negative predictions below this probability are treated as neutral.
SENTIMENT_CONFIDENCE_THRESHOLD = 0.45
# Minimum cosine similarity for an FAQ answer to be returned.
FAQ_SIMILARITY_THRESHOLD = 0.30
# For order-related questions without an order ID, an FAQ answer is shown only
# if the match is this strong; otherwise the bot asks for the order ID.
FAQ_STRONG_MATCH_THRESHOLD = 0.50
# Searching FAQs of *other* intents (or when the intent is unknown) is riskier,
# so a stricter similarity is required before such an answer is used.
FAQ_CROSS_INTENT_THRESHOLD = 0.45

# --------------------------------------------------------------------------
# Conversation management
# --------------------------------------------------------------------------
MAX_ORDER_ID_ATTEMPTS = 2     # re-prompts before the bot stops asking
NEGATIVE_STREAK_LIMIT = 3     # consecutive negative messages -> human agent
FALLBACK_STREAK_LIMIT = 3     # consecutive "not understood" replies -> human agent

UNKNOWN_INTENT = "unknown"

# Intents that need an order ID before the bot can give a specific answer.
ORDER_INTENTS = {
    "order_status",
    "order_cancellation",
    "refund_request",
    "return_request",
    "delivery_issues",
}

# Human-readable names, used in the UI and the reports.
INTENT_DISPLAY_NAMES = {
    "order_status": "Order Status",
    "order_cancellation": "Order Cancellation",
    "refund_request": "Refund Request",
    "payment_issues": "Payment Issues",
    "product_information": "Product Information",
    "delivery_issues": "Delivery Issues",
    "return_request": "Return Request",
    "account_issues": "Account Issues",
    "greeting": "Greeting",
    "general_enquiry": "General Enquiry",
    "goodbye": "Goodbye / Thanks",
    "human_agent": "Human Agent Request",
    "unknown": "Unknown",
}
