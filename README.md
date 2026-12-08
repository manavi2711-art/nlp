# Intelligent Customer Support System Using Natural Language Processing

A customer support chatbot for a fictional online store, **ShopEase**. It understands customer
queries, identifies their intent, analyses sentiment, extracts entities such as order IDs, and
replies using FAQ retrieval, a sample order database and multi-turn dialogue.

It is a **pure NLP + machine learning project**. It uses no LLMs, external AI APIs, API keys or
cloud services. All processing runs locally with Python libraries (NLTK, scikit-learn, spaCy) and
models trained on the datasets in `data/`.

---

## Features

| Feature | Technique | Module |
|---|---|---|
| Text preprocessing | NLTK tokenization, domain-aware stopword removal, WordNet lemmatization | `src/preprocessing.py` |
| Intent classification (12 intents) | TF-IDF + Logistic Regression (compared with Multinomial Naive Bayes), confidence threshold for unknown queries | `src/intent_classifier.py` |
| Sentiment analysis (positive / negative / neutral) | TF-IDF + Logistic Regression | `src/sentiment_analyzer.py` |
| FAQ answering | TF-IDF + cosine similarity, intent-guided, similarity threshold, fallback | `src/faq_retriever.py` |
| Named entity recognition | Regular expressions + spaCy PhraseMatcher gazetteer + spaCy NER (optional) | `src/entity_extractor.py` |
| Multi-turn conversation | Dialogue state, slot filling (order ID), yes/no confirmation, context memory | `src/conversation_manager.py` |
| Sentiment-aware replies | Empathetic / appreciative tone, editable templates | `src/response_generator.py` |
| Order and product lookup | Simulated order database and product catalogue (JSON) | `src/knowledge_base.py` |
| Human hand-over | Support tickets on request, after repeated negative or misunderstood messages, and for delivery investigations | `src/chatbot.py` |
| Logging and analytics | SQLite chat logs and tickets, dashboard | `src/database.py`, `app.py` |
| Evaluation | Train/test split, 5-fold CV, accuracy / precision / recall / F1, confusion matrices, threshold analysis | `src/training.py` |

Intents: Order Status, Order Cancellation, Refund Request, Payment Issues, Product Information,
Delivery Issues, Return Request, Account Issues, Greeting, General Enquiry, plus Goodbye/Thanks
and Human Agent Request.

---

## Architecture

```mermaid
flowchart TD
    U[Customer message] --> P[Preprocessing<br/>NLTK: clean, tokenize,<br/>stopwords, lemmatize]
    U --> N[Entity extraction<br/>regex + spaCy]
    P --> I[Intent classifier<br/>TF-IDF + Logistic Regression]
    P --> S[Sentiment analyser<br/>TF-IDF + Logistic Regression]
    I --> D{Dialogue manager<br/>conversation state}
    N --> D
    S --> D
    D -->|order intents + order ID| O[(Order database)]
    D -->|product question| C[(Product catalogue)]
    D -->|other questions| F[FAQ retrieval<br/>TF-IDF + cosine similarity]
    D -->|missing order ID| Q[Ask for order ID]
    D -->|agent requested / repeated failure| T[(Support ticket)]
    O --> R[Response generator<br/>templates + sentiment tone]
    C --> R
    F --> R
    Q --> R
    T --> R
    R --> A[Bot reply]
    R --> L[(SQLite chat log)]
```

**How one message is handled**

1. The text is preprocessed (`"Where's my ORDER??"` becomes `"where order"`). The original text is kept.
2. Entities are extracted from the original text (order ID, e-mail, phone, amount, date, product).
3. The intent model predicts class probabilities. If the best probability is below **0.40**, or the
   message contains no known words, the intent is `unknown`.
4. The sentiment model labels the message positive, negative or neutral.
5. The dialogue manager decides the action:
   * If the bot is waiting for an order ID (or a yes/no answer), the message completes that request,
     unless the customer clearly changed the topic.
   * Order intents look up the order and apply business rules: a processing order can be cancelled,
     a shipped one cannot, returns are allowed only within the return window, and so on. If no order
     ID is given, the bot answers a general question from the FAQ or asks for the ID.
   * Product questions use the product catalogue.
   * Other intents are answered from the FAQ when the cosine similarity is at least **0.30**
     (0.45 for FAQs of other intents). Otherwise the bot gives a **fallback** reply instead of guessing.
6. The reply is adapted to the sentiment: an empathetic opening for negative messages and a polite
   acknowledgement for positive ones. After 3 negative or 3 misunderstood messages in a row, the bot
   raises a support ticket for a human agent.
7. Every turn is logged to SQLite for the analytics dashboard.

---

## Project structure

```
customer_support_nlp/
├── app.py                    Streamlit web app (Chat, Analytics, Model performance)
├── run_app.py                One-command launcher: sets up .venv, then starts the app
├── run_app.bat / run_app.sh  Double-click (Windows) / shell (Mac, Linux) shortcuts for run_app.py
├── chat_cli.py               Terminal chat (use --debug to see the NLP analysis)
├── train.py                  Trains and evaluates both models
├── setup_resources.py        Downloads NLTK data and the spaCy model
├── requirements.txt
├── data/
│   ├── intents.csv           799 labelled customer queries (12 intents)
│   ├── sentiment.csv         400 labelled messages (positive / negative / neutral)
│   ├── out_of_scope.csv      30 unrelated questions (evaluation only)
│   ├── faq.json              55 FAQs: question, answer, intent, category, keywords
│   ├── orders.json           12 sample orders (simulated order database)
│   ├── products.json         11 products with aliases (used for NER and answers)
│   └── response_templates.json  every bot reply template (editable)
├── src/
│   ├── config.py             paths, thresholds, constants
│   ├── preprocessing.py      NLTK preprocessing pipeline
│   ├── text_classifier.py    shared TF-IDF + classifier wrapper
│   ├── intent_classifier.py  intent prediction + unknown-query handling
│   ├── sentiment_analyzer.py sentiment prediction
│   ├── faq_retriever.py      TF-IDF + cosine similarity FAQ search
│   ├── entity_extractor.py   regex + spaCy named entity recognition
│   ├── knowledge_base.py     order database and product catalogue
│   ├── conversation_manager.py  dialogue state and slot filling
│   ├── response_generator.py    templates and sentiment-based tone
│   ├── database.py           SQLite logs and tickets
│   ├── chatbot.py            pipeline that connects all components
│   └── training.py           training, evaluation and report generation
├── models/                   trained models (.joblib)
├── reports/                  metrics.json and confusion matrices
├── logs/                     SQLite database (created at runtime)
├── tests/                    pytest test suite (53 tests)
└── docs/PROJECT_REPORT.md    methodology, results and discussion
```

---

## Quick start (one command)

Requires **Python 3.9 or newer**. On Windows, tick "Add python.exe to PATH" when installing Python.

- **Windows:** double-click `run_app.bat`.
- **Mac / Linux:** open a terminal in the project folder and run `sh run_app.sh`.
- **Any system:** `python run_app.py`

The first run creates a virtual environment in `.venv`, installs `requirements.txt` and downloads
the NLTK data and spaCy model (needs internet, takes a few minutes). After that the app starts
in a few seconds. The launcher opens **http://localhost:8501** in your browser. Keep the window
open while you use the app and press **Ctrl+C** to stop it.

The launcher runs the virtual environment's own Python, which has the same effect as activating
it. To reinstall the libraries, delete `.venv/setup_complete.txt` (or the whole `.venv` folder).

## Manual setup

The same steps by hand, if you prefer to run them yourself.

```bash
cd customer_support_nlp
python -m venv .venv
```

Activate the virtual environment. On Windows:

```bash
.venv\Scripts\activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the libraries and download the language resources (one time, needs internet):

```bash
pip install -r requirements.txt
```

```bash
python setup_resources.py
```

`setup_resources.py` downloads the NLTK data (punkt, stopwords, wordnet) and the optional spaCy
model `en_core_web_sm`. If the spaCy model can't be downloaded, entity recognition still works with
rules only.

## Running

Train and evaluate the models. This prints the comparison tables and writes `models/` and `reports/`:

```bash
python train.py
```

Start the web app (it opens at http://localhost:8501):

```bash
streamlit run app.py
```

Or chat in the terminal:

```bash
python chat_cli.py --debug
```

Run the tests:

```bash
pytest
```

Trained models are included, so the app starts straight away. If they are missing or were saved
with an incompatible scikit-learn version, the app retrains them automatically on start-up (about 20 seconds).

### Sample order IDs for demos

| Order ID | Status | Good for showing |
|---|---|---|
| ORD1024 | Shipped | order tracking (example from the problem statement) |
| ORD1002 | Processing | successful cancellation and refund |
| ORD1004 | Out for delivery | order status |
| ORD1001 | Delivered | "delivered but not received" ticket, return |
| ORD1008 | Delivered, returnable | return request |
| ORD1006 | Delivered, return window closed | rejected return |
| ORD1009 | Delayed in transit | delay handling and ticket |
| ORD1005 | Cancelled | refund status (initiated) |
| ORD1007 | Returned | refund status (completed) |

### Example conversation

```
Customer: Hi
Bot:      Hello! Welcome to ShopEase customer support. How can I help you today?
Customer: Where is my order?
Bot:      Sure, I can check that for you. Please provide your order ID (for example, ORD1024).
Customer: ORD1024
Bot:      Your order ORD1024 (Smart Watch) has been shipped with SwiftShip Logistics
          (tracking ID SS7781024). Expected delivery: 10 Dec 2026.
Customer: I want to cancel it
Bot:      Just to confirm: do you want to cancel order ORD1024 (Smart Watch)? Please reply yes or no.
Customer: yes
Bot:      Your order ORD1024 has already left our warehouse (status: Shipped), so it can no longer
          be cancelled. You can refuse the delivery, or raise a return once it arrives.
Customer: I was charged twice, Rs 2,500 deducted on 5th December. So frustrating!
Bot:      I understand how frustrating this must be, and I apologise. Sometimes the bank holds the
          amount twice for a failed attempt. The duplicate amount is released automatically within
          5-7 business days. ...
          I've noted the amount of ₹2,500 for reference. I've noted the date you mentioned (05 Dec).
          If you'd prefer, type 'talk to an agent' and I'll connect you with a human executive.
```

---

## Results

From `python train.py`: stratified 80/20 split, with models selected by 5-fold cross-validation
macro F1 on the training split.

**Intent classification** (799 sentences, 12 classes, 160 test sentences)

| Algorithm | CV macro F1 | Test accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Logistic Regression** (selected) | 0.883 ± 0.028 | **0.875** | 0.886 | 0.873 | 0.875 |
| Multinomial Naive Bayes | 0.854 ± 0.036 | 0.831 | 0.847 | 0.831 | 0.833 |

**Sentiment analysis** (400 sentences, 3 classes, 80 test sentences)

| Algorithm | CV macro F1 | Test accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Logistic Regression** (selected) | 0.855 ± 0.032 | **0.812** | 0.814 | 0.807 | 0.808 |
| Multinomial Naive Bayes | 0.829 ± 0.039 | 0.825 | 0.841 | 0.820 | 0.826 |

**Unknown-query handling.** With the 0.40 threshold, the intent model accepts 86.9% of in-domain
test questions, with 91.4% accuracy on the accepted ones. Through the complete chatbot,
**87% of out-of-scope questions** (weather, jokes, general knowledge) get a fallback reply, because
an FAQ answer also needs enough cosine similarity.

Confusion matrices are saved in `reports/` and shown in the app's *Model performance* page. Most
remaining intent errors are between Order Status and Delivery Issues ("my order hasn't arrived"
fits both) and General Enquiry, which covers many unrelated topics.

> The datasets are small and were written for this project, so the numbers show how well the
> approach works on this domain, not how it would perform on real customer traffic.

---

## Configuration

All thresholds are in `src/config.py`:

| Setting | Value | Meaning |
|---|---|---|
| `INTENT_CONFIDENCE_THRESHOLD` | 0.40 | below this, the intent is "unknown" |
| `SENTIMENT_CONFIDENCE_THRESHOLD` | 0.45 | weak positive/negative predictions count as neutral |
| `FAQ_SIMILARITY_THRESHOLD` | 0.30 | minimum cosine similarity for an FAQ answer |
| `FAQ_CROSS_INTENT_THRESHOLD` | 0.45 | stricter minimum when searching FAQs of other intents |
| `FAQ_STRONG_MATCH_THRESHOLD` | 0.50 | order questions without an ID get an FAQ answer only above this |
| `MAX_ORDER_ID_ATTEMPTS` | 2 | times the bot re-asks for a valid order ID |
| `NEGATIVE_STREAK_LIMIT` / `FALLBACK_STREAK_LIMIT` | 3 / 3 | consecutive messages before hand-over to a human |

To extend the bot, add rows to `data/intents.csv` or `data/sentiment.csv`, entries to
`data/faq.json`, or edit replies in `data/response_templates.json`, then run `python train.py`.

## Limitations and future scope

* Bag-of-words models ignore word order beyond single words, and the datasets are small. Spelling
  mistakes and unseen phrasings lower accuracy.
* The order database is simulated. A real deployment would call the company's order system.
* Possible extensions: a spelling corrector, word embeddings (Word2Vec/GloVe) as features, a larger
  real-world dataset, Hindi/Hinglish support, and an admin page for editing FAQs.

See `docs/PROJECT_REPORT.md` for the full methodology and discussion.
