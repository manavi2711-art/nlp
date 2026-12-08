# Intelligent Customer Support System Using Natural Language Processing

*Project report: 7th semester, Artificial Intelligence & Data Science*

---

## Abstract

Online stores receive large numbers of repetitive customer queries about order status,
cancellations, refunds, returns, payments and accounts. This project builds an intelligent
customer support chatbot that answers such queries automatically using traditional Natural
Language Processing (NLP) and Machine Learning (ML), without large language models or external
AI services.

Customer messages are preprocessed with NLTK. A TF-IDF + Logistic Regression model classifies
them into 12 intents (87.5% test accuracy), and a second model of the same type detects sentiment
(81.2% test accuracy). Entities such as order IDs, e-mails, amounts, dates and product names are
extracted with regular expressions and spaCy. Answers come from a 55-entry FAQ base using cosine
similarity, from a simulated order database, or from response templates. A dialogue manager
handles multi-turn conversations, for example asking for a missing order ID. Replies adapt their
tone to the customer's sentiment, and the bot hands the conversation to a human agent when it
cannot help. Confidence and similarity thresholds keep the system from answering questions it
does not understand: 87% of out-of-scope questions receive a fallback reply.

---

## 1. Introduction

Customer support is one of the most common applications of NLP. Most support queries fall into a
small number of categories and can be answered from a knowledge base or by looking up an order. A
chatbot that resolves these queries reduces waiting time for customers and workload for support
staff, and passes complex or emotional cases to humans.

The project demonstrates the classical NLP pipeline (text preprocessing, feature extraction,
supervised classification, information retrieval, named entity recognition and dialogue
management) in a complete, working application.

## 2. Problem statement and objectives

**Problem:** Build a chatbot that understands free-text customer queries for an e-commerce store
and responds appropriately, using only locally trained NLP/ML models.

**Objectives**

1. Preprocess customer text with standard NLP techniques.
2. Classify the intent of a query with a supervised ML model and report its confidence.
3. Detect the sentiment of a query and adapt the reply's tone to it.
4. Retrieve relevant FAQ answers using TF-IDF and cosine similarity, with a fallback when no FAQ is relevant.
5. Extract entities (order IDs, dates, products, e-mails, amounts) and use them in replies.
6. Support multi-turn conversations, such as asking for and remembering an order ID.
7. Recognise unknown or out-of-scope queries instead of giving wrong answers.
8. Evaluate the models with standard metrics and present the results.

**Constraints:** no LLM or paid APIs, no cloud AI services, no RAG or vector databases. The
system must remain understandable and achievable for a student team.

## 3. System architecture

```
Customer message
   │
   ├──► Preprocessing (NLTK) ──► Intent classifier (TF-IDF + LR) ──┐
   │                         └─► Sentiment analyser (TF-IDF + LR) ─┤
   └──► Entity extractor (regex + spaCy) ──────────────────────────┤
                                                                   ▼
                                    Dialogue manager (conversation state)
                       ┌────────────┬──────────────┬───────────────┼──────────────┐
                       ▼            ▼              ▼               ▼              ▼
                 Order database  Product      FAQ retrieval   Ask for missing  Human agent
                 (JSON, rules)   catalogue    (cosine sim.)   information      ticket (SQLite)
                       └────────────┴──────────────┴───────────────┴──────────────┘
                                                   ▼
                            Response generator (templates + sentiment tone)
                                                   ▼
                                 Bot reply  +  log entry (SQLite)
```

| Module | Responsibility |
|---|---|
| `preprocessing.py` | cleaning, tokenization, stopword removal, lemmatization |
| `text_classifier.py` | shared TF-IDF + classifier pipeline, save/load |
| `intent_classifier.py` | intent prediction, confidence threshold |
| `sentiment_analyzer.py` | sentiment prediction |
| `faq_retriever.py` | FAQ vectorisation and cosine-similarity search |
| `entity_extractor.py` | rule-based and spaCy entity recognition |
| `knowledge_base.py` | order database, product catalogue, business rules |
| `conversation_manager.py` | dialogue state, slot filling, escalation counters |
| `response_generator.py` | reply templates, sentiment-based tone |
| `database.py` | SQLite chat logs and support tickets |
| `chatbot.py` | connects all components into one pipeline |
| `training.py` | training, evaluation, reports |
| `app.py`, `chat_cli.py` | user interfaces |

## 4. Datasets

All datasets were written for this project and are stored in `data/`.

| File | Contents | Size |
|---|---|---|
| `intents.csv` | customer queries labelled with one of 12 intents | 799 sentences (50-80 per intent) |
| `sentiment.csv` | customer messages labelled positive / negative / neutral | 400 sentences (125 / 125 / 150) |
| `out_of_scope.csv` | unrelated questions, used only for evaluation | 30 sentences |
| `faq.json` | question, answer, intent, category, keywords | 55 FAQs |
| `orders.json` | sample orders with status, courier, dates, refund info | 12 orders |
| `products.json` | products with aliases, price, stock, colours, warranty | 11 products |

The intent sentences vary in style: formal ("Kindly let me know the delivery status"), informal
("wheres my stuff"), short ("refund pls") and long, with and without order IDs. Sentiment labels
follow one rule: a message expressing dissatisfaction, frustration or a complaint is *negative*;
praise or thanks is *positive*; a factual request or statement is *neutral*.

## 5. Methodology

### 5.1 Text preprocessing

| Step | Example: `"I'm not happy, my orders weren't shipped!!"` |
|---|---|
| Lowercase + expand contractions | `i am not happy, my orders were not shipped!!` |
| Remove URLs, e-mails, tokens with digits, punctuation | `i am not happy my orders were not shipped` |
| Tokenize (`nltk.word_tokenize`) | `[i, am, not, happy, my, orders, were, not, shipped]` |
| Remove stopwords | `[not, happy, orders, not, shipped]` |
| Lemmatize (WordNet, verb then noun) | `[not, happy, order, not, ship]` |

The NLTK English stopword list removes words that matter here, so the project uses a
**domain-aware stopword list**: negations (*not, no, never*) are kept because they reverse
sentiment, and question words (*where, when, how, why, what*) are kept because they signal intent
("*where* is my order" → order status). Order IDs, amounts and e-mails are removed from the text
given to the classifiers, because the entity extractor handles them separately.

### 5.2 Feature extraction: TF-IDF

Each processed sentence is converted to a sparse vector. The weight of term *t* in document *d* is

  tf-idf(t, d) = (1 + log tf(t, d)) × idf(t),  where idf(t) = ln((1 + N) / (1 + df(t))) + 1

*N* is the number of training sentences and *df(t)* the number of sentences containing *t*.
Sub-linear term frequency (`1 + log tf`) reduces the effect of repeated words, and vectors are
L2-normalised. Words that appear in every class get low weights, and words specific to one class
get high weights. Unigrams gave a higher cross-validated F1 than unigrams + bigrams on these
dataset sizes (5-fold CV macro F1, Logistic Regression: intent 0.887 vs 0.871; sentiment 0.859 vs
0.855), so the classifiers use single words.

### 5.3 Intent classification

Two classifiers were compared:

* **Multinomial Naive Bayes** applies Bayes' theorem with the assumption that words are
  independent given the class: P(c | d) ∝ P(c) ∏ P(w | c). Laplace smoothing (α = 1) is used.
* **Logistic Regression** (multinomial / softmax) learns a weight vector **w**<sub>c</sub> per
  class: P(c | x) = exp(**w**<sub>c</sub>·x + b<sub>c</sub>) / Σ<sub>k</sub> exp(**w**<sub>k</sub>·x + b<sub>k</sub>).
  It uses C = 10 (weak regularisation suits short texts) and balanced class weights, because the
  greeting, goodbye and human-agent classes are smaller.

The data was split 80/20 with stratification. The algorithm with the best 5-fold cross-validated
macro F1 on the training split (Logistic Regression) was selected, evaluated on the test split,
and then retrained on all data for deployment.

**Unknown queries.** The predicted intent is replaced by `unknown` if (a) none of the message's
words occur in the training vocabulary, or (b) the highest class probability is below 0.40.

### 5.4 Sentiment analysis

The same TF-IDF + Logistic Regression approach is trained on `sentiment.csv`. To avoid apologising
or thanking by mistake, a positive or negative prediction with probability below 0.45 is treated
as neutral. The result changes the reply:

| Sentiment | Effect on reply |
|---|---|
| Negative | empathetic opening ("I understand how frustrating this must be…"), offer of a human agent |
| Positive | polite acknowledgement ("Thank you for your kind words!") |
| Neutral | standard reply |

### 5.5 FAQ retrieval with cosine similarity

Every FAQ is represented by a TF-IDF vector (unigrams and bigrams) of its question plus keywords.
For a query vector **q** and FAQ vector **d**:

  cos(**q**, **d**) = (**q** · **d**) / (‖**q**‖ ‖**d**‖)

Retrieval is intent-guided. FAQs of the predicted intent are searched first (minimum similarity
0.30). If none qualifies, all FAQs are searched with a stricter minimum of 0.45. If no FAQ is
similar enough, the bot gives a fallback reply instead of a random answer.

### 5.6 Named entity recognition

| Entity | Method | Example → normalised value |
|---|---|---|
| ORDER_ID | regex (`ORD1024`, `order no 1024`, `#1024`); a bare number counts only when the bot has asked for an order ID | `ord-1024` → `ORD1024` |
| EMAIL | regex | `priya@example.com` |
| PHONE | regex (Indian mobile numbers) | `+91 98765 43210` → `9876543210` |
| MONEY | regex (₹, Rs, INR, $, "rupees") | `Rs. 2,500` → `₹2,500` |
| DATE | regex (numeric, "5th December", "Dec 5", relative words) + spaCy NER | `5th of December 2026` → `05 Dec 2026` |
| PRODUCT | spaCy `PhraseMatcher` over product names and aliases (a gazetteer) | `smartwatch` → `Smart Watch` |

When matches overlap, the more reliable rule wins. For example, in "I paid Rs 1500" the number is
an amount, not an order ID. If the spaCy model `en_core_web_sm` is installed, its statistical NER
adds further DATE and MONEY mentions.

Entities are used in replies: order IDs drive order lookups, products drive catalogue answers,
and e-mails, amounts and dates are confirmed back to the customer.

### 5.7 Conversation management

The `ConversationManager` stores the chat history and a small dialogue state:

* **Pending request (slot filling):** "Where is my order?" without an ID → the bot asks for it and
  remembers the pending intent. The next message is checked for an order ID first. If the customer
  changes the topic, the pending request is dropped. After 2 invalid answers the bot stops asking.
* **Context memory:** the last order ID discussed is remembered. For read-only requests (status,
  refund, delivery) it is reused automatically. Cancellations and returns change the order, so the
  bot first asks for a *yes/no confirmation*.
* **Escalation counters:** 3 consecutive negative messages, or 3 consecutive messages the bot
  could not understand, create a support ticket for a human agent.

### 5.8 Business rules and response generation

`knowledge_base.py` decides the outcome of each order request. For example, a cancellation
succeeds only while the order is *Processing*, and a return is accepted only if the order was
delivered within the return window. "Delivered but not received" and delayed shipments open an
investigation ticket. The outcome selects a template in `response_templates.json`, which is
filled with order details. Keeping all replies in a JSON file separates wording from code.

## 6. Implementation

| Component | Technology |
|---|---|
| Language | Python 3.9+ |
| NLP | NLTK (tokenizer, stopwords, WordNet lemmatizer), spaCy (PhraseMatcher, optional NER model) |
| Machine learning | scikit-learn (TfidfVectorizer, LogisticRegression, MultinomialNB, metrics) |
| Storage | JSON / CSV datasets, joblib model files, SQLite (chat logs, tickets) |
| Interface | Streamlit web app (Chat, Analytics, Model performance); terminal chat |
| Testing | pytest (53 tests) |

The Streamlit app can show the full NLP analysis of every reply: preprocessing steps, top-3
intent probabilities, sentiment, entities, the matched FAQ and its similarity score, and the
dialogue state.

## 7. Results

### 7.1 Intent classification (160 test sentences)

| Algorithm | CV macro F1 (5-fold) | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.883 ± 0.028** | **0.875** | 0.886 | 0.873 | 0.875 |
| Multinomial Naive Bayes | 0.854 ± 0.036 | 0.831 | 0.847 | 0.831 | 0.833 |

Per-class F1 of the selected model: refund request 1.00, payment issues 0.97, return request
0.97, account issues 0.96, order cancellation 0.96, human agent 0.95, product information 0.87,
greeting 0.80, goodbye 0.78, order status 0.77, general enquiry 0.74, delivery issues 0.73.

The confusion matrix (`reports/intent_confusion_matrix.png`) shows that most errors are
**order status ↔ delivery issues**: "my order hasn't arrived" can be read either way. Both
intents ask for the order ID, so the error has little effect on the conversation. **General
enquiry** covers many unrelated topics (shipping charges, gift cards, store hours), so it has
the lowest precision. Short greetings and goodbyes made of words not seen in training ("Howdy",
"Cheers") are another source of error.

### 7.2 Sentiment analysis (80 test sentences)

| Algorithm | CV macro F1 (5-fold) | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.855 ± 0.032** | 0.812 | 0.814 | 0.807 | 0.808 |
| Multinomial Naive Bayes | 0.829 ± 0.039 | 0.825 | 0.841 | 0.820 | 0.826 |

Logistic Regression was selected on cross-validation. Naive Bayes scored slightly higher on this
small test set (80 sentences), which shows how much test results vary at this size; the
cross-validation estimate is more reliable. Negative recall (0.68) is the weakest: mild
complaints without strong words ("still no update") are sometimes classed as neutral.

### 7.3 Confidence threshold and out-of-scope queries

| Threshold | In-domain answered | Accuracy when answered | Out-of-scope rejected by classifier |
|---|---|---|---|
| 0.20 | 96.9% | 90.3% | 16.7% |
| 0.30 | 93.1% | 91.3% | 23.3% |
| **0.40** | **86.9%** | **91.4%** | **33.3%** |
| 0.50 | 81.2% | 93.1% | 40.0% |
| 0.60 | 68.1% | 95.4% | 50.0% |

A higher threshold rejects more unrelated questions but also more genuine ones. 0.40 keeps 87% of
in-domain questions. The classifier alone rejects only a third of out-of-scope questions, because
everyday words like "what", "today" or "order" also occur in the training data. The **FAQ
similarity threshold** acts as a second guard, and through the complete chatbot **87% (26/30)**
of out-of-scope questions receive a fallback reply. The rest were harmless: "Order a pizza for me"
was taken as an order request and the bot asked for an order ID; "Tell me a joke" made the bot ask
which product the customer meant.

### 7.4 Functional testing

| Test scenario | Expected behaviour | Result |
|---|---|---|
| "Where is my order?" → "ORD1024" | ask for ID, then show shipping status | Pass |
| "Where is my order?" → "1024" | bare number accepted as order ID | Pass |
| "Cancel order ORD1002" → status query | cancelled, status now shows Cancelled | Pass |
| "Cancel order ORD1024" (shipped) | cancellation refused with explanation | Pass |
| Track ORD1002 → "cancel it" → "yes" | confirmation asked, then cancelled | Pass |
| Pending order ID → payment question | topic change detected | Pass |
| Two invalid order-ID replies | bot stops asking | Pass |
| ORD1001 "delivered but not received" | investigation ticket created | Pass |
| "I want to talk to a human" | ticket created | Pass |
| 3 negative messages in a row | automatic escalation | Pass |
| "What is the capital of France?" | fallback reply | Pass |
| "Is the bluetooth speaker in stock?" | catalogue answer (out of stock) | Pass |
| Password reset with an e-mail | FAQ answer + e-mail confirmed | Pass |

These scenarios are automated in `tests/test_chatbot.py`. With the unit tests for preprocessing,
entities and models, the suite has 53 tests, all passing.

## 8. Limitations

* The datasets are small and were written for this project, so the results show feasibility, not
  production performance on real customer traffic.
* Bag-of-words features ignore word order and meaning. Synonyms not seen in training (e.g.
  "consignment" for "order") and spelling mistakes reduce accuracy.
* The order database is simulated, and changes made during a chat are kept only for that session.
* Only English is supported. Code-mixed Hinglish queries are common in India and are not handled.
* The yes/no reader and the escalation rules are simple heuristics.

## 9. Future scope

* Spelling correction (e.g. edit-distance based) before classification.
* Word embeddings (Word2Vec, GloVe, fastText) or character n-grams for better handling of unseen words.
* Collect real (anonymised) customer queries and retrain periodically from the chat logs.
* Hindi / Hinglish support with transliteration.
* An admin page to add FAQs and review tickets.
* Integration with a real order-management system through its API.

## 10. Conclusion

The project shows that a useful, explainable customer support chatbot can be built with
classical NLP and machine learning alone. TF-IDF with Logistic Regression reached 87.5% intent
accuracy and 81.2% sentiment accuracy on held-out data. Cosine-similarity retrieval, rule-based
entity extraction and a simple dialogue manager turn these predictions into helpful multi-turn
conversations. Confidence and similarity thresholds, a fallback reply and hand-over to human
agents make the system admit when it does not know an answer instead of guessing.

## References

1. S. Bird, E. Klein and E. Loper, *Natural Language Processing with Python*, O'Reilly, 2009 (NLTK).
2. D. Jurafsky and J. H. Martin, *Speech and Language Processing*, 3rd ed. draft: chapters on
   Naive Bayes, Logistic Regression, information retrieval and chatbots/dialogue systems.
3. C. D. Manning, P. Raghavan and H. Schütze, *Introduction to Information Retrieval*, Cambridge
   University Press, 2008: TF-IDF and the vector space model.
4. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", *JMLR* 12, 2011.
5. M. Honnibal et al., *spaCy: Industrial-strength Natural Language Processing in Python*.
6. G. A. Miller, "WordNet: A Lexical Database for English", *Communications of the ACM*, 1995.
