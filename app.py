"""
Web interface for the customer support chatbot (Streamlit).

Run from the project folder:
    streamlit run app.py

Pages
    Chat               - talk to the bot; optionally see the NLP analysis of every reply
    Analytics          - intent / sentiment statistics and support tickets from the chat logs
    Model performance  - evaluation results produced by train.py
"""
import json

import pandas as pd
import streamlit as st

from src import config
from src.chatbot import CustomerSupportBot, NLPEngine
from src.database import SupportDatabase

st.set_page_config(page_title=f"{config.STORE_NAME} Support Assistant", page_icon="💬", layout="wide")

BAR_COLOR = "#257de0"  # one colour for single-series bar charts

SAMPLE_QUERIES = [
    "Hi there!",
    "Where is my order?",
    "Cancel order ORD1002",
    "My package was marked delivered but I never got it",
    "When will I get my refund for ORD1005?",
    "I want to return order ORD1008",
    "I was charged twice, Rs 2,500 was deducted",
    "Is the bluetooth speaker in stock?",
    "I forgot my password, my email is priya@example.com",
    "What are your working hours?",
    "This is the worst service ever!",
    "I want to talk to a human",
]

ACTION_NAMES = {
    "greeting": "Greeting", "goodbye": "Goodbye",
    "faq_answer": "FAQ answer", "fallback": "Fallback (not understood)",
    "order_lookup": "Order lookup", "order_not_found": "Order not found",
    "ask_order_id": "Asked for order ID", "reask_order_id": "Asked again for order ID",
    "slot_give_up": "Stopped asking for order ID",
    "confirm_order": "Asked for confirmation", "confirmation_reask": "Asked again for confirmation",
    "confirmation_declined": "Confirmation declined", "confirmation_give_up": "No confirmation given",
    "product_lookup": "Product lookup", "ask_product": "Asked which product",
    "human_handoff": "Handed to human agent",
}

SAMPLE_ORDERS = {
    "ORD1024": "Shipped",
    "ORD1002": "Processing (can be cancelled)",
    "ORD1004": "Out for delivery",
    "ORD1001": "Delivered",
    "ORD1008": "Delivered (returnable)",
    "ORD1009": "Delayed in transit",
    "ORD1005": "Cancelled, refund initiated",
    "ORD1007": "Returned, refund completed",
}


# ---------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Loading NLP models (they are trained automatically on the first run)...")
def load_engine() -> NLPEngine:
    return NLPEngine.load()


@st.cache_resource
def load_database() -> SupportDatabase:
    return SupportDatabase()


def get_bot() -> CustomerSupportBot:
    """One bot (with its own conversation state) per browser session."""
    if "bot" not in st.session_state:
        st.session_state.bot = CustomerSupportBot(load_engine(), load_database())
        st.session_state.messages = []
    return st.session_state.bot


def display_name(intent: str) -> str:
    return config.INTENT_DISPLAY_NAMES.get(intent, str(intent).replace("_", " ").title())


def action_name(action: str) -> str:
    return ACTION_NAMES.get(action, str(action).replace("_", " ").capitalize())


def markdown_safe(text: str) -> str:
    return text.replace("$", "\\$")  # "$" would otherwise start a LaTeX formula


# ---------------------------------------------------------------- chat page
def render_analysis(analysis: dict) -> None:
    """Show how the NLP pipeline processed one customer message."""
    intent, sentiment = analysis["intent"], analysis["sentiment"]
    with st.expander("NLP analysis of this message"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Intent**")
            label = display_name(analysis["final_intent"])
            if analysis["final_intent"] != intent["predicted_intent"]:
                label += f"  (model: {display_name(intent['predicted_intent'])})"
            st.write(label)
            st.progress(min(intent["confidence"], 1.0), text=f"Confidence {intent['confidence']:.0%}")
        with col2:
            st.markdown("**Sentiment**")
            st.write(sentiment["label"].title())
            st.progress(min(sentiment["confidence"], 1.0), text=f"Confidence {sentiment['confidence']:.0%}")
        with col3:
            st.markdown("**Response strategy**")
            st.write(action_name(analysis["action"]))
            faq = analysis.get("faq_match")
            if faq:
                st.caption(f"FAQ {faq['faq_id']}: \"{faq['question']}\" (cosine similarity {faq['score']:.2f})")
            if analysis.get("ticket_id"):
                st.caption(f"Ticket raised: {analysis['ticket_id']}")

        col4, col5 = st.columns(2)
        with col4:
            st.markdown("**Top intent probabilities**")
            if intent["top_intents"]:
                st.dataframe(pd.DataFrame(
                    [(display_name(i), f"{p:.1%}") for i, p in intent["top_intents"]],
                    columns=["Intent", "Probability"]), hide_index=True)
            else:
                st.caption("No known words - the intent model cannot make a prediction.")
        with col5:
            st.markdown("**Named entities**")
            if analysis["entities"]:
                st.dataframe(pd.DataFrame(analysis["entities"])[["text", "label", "value", "source"]],
                             hide_index=True)
            else:
                st.caption("No entities found.")

        pre = analysis["preprocessing"]
        st.markdown("**Preprocessing steps (NLTK)**")
        st.code(
            f"Original         : {pre['original']}\n"
            f"Cleaned          : {pre['cleaned']}\n"
            f"Tokens           : {pre['tokens']}\n"
            f"Stopwords removed: {pre['after_stopword_removal']}\n"
            f"Lemmatized       : {pre['lemmas']}",
            language="text",
        )
        st.caption(f"Conversation state: {json.dumps(analysis['state'])}  |  NER: {analysis['ner_backend']}")


def chat_page() -> None:
    bot = get_bot()

    with st.sidebar:
        st.subheader("Chat options")
        show_analysis = st.toggle("Show NLP analysis", value=True)
        if st.button("Clear chat", icon="🗑️", width="stretch"):
            bot.reset()
            st.session_state.messages = []
            st.rerun()

        st.subheader("Try an example")
        for i, query in enumerate(SAMPLE_QUERIES):
            if st.button(query, key=f"sample_{i}", width="stretch", type="tertiary"):
                st.session_state.queued_prompt = query

        st.subheader("Sample order IDs")
        st.dataframe(pd.DataFrame(SAMPLE_ORDERS.items(), columns=["Order ID", "Status"]), hide_index=True)

    st.title(f"💬 {config.STORE_NAME} Customer Support Assistant")
    st.caption("Intent classification and sentiment analysis with TF-IDF + Logistic Regression, "
               "FAQ retrieval with cosine similarity, and entity recognition with spaCy and "
               "regular expressions. Everything runs locally, with no external AI services.")

    if not st.session_state.messages:
        with st.chat_message("assistant"):
            st.markdown("Hello! I can help you track orders, cancel orders, check refunds, raise returns, "
                        "and answer payment, product and account questions. How can I help you today?")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(markdown_safe(message["text"]))
            if message["role"] == "assistant" and show_analysis and message.get("analysis"):
                render_analysis(message["analysis"])

    prompt = st.chat_input("Type your question, e.g. 'Where is my order?'")
    prompt = prompt or st.session_state.pop("queued_prompt", None)
    if prompt:
        reply = bot.respond(prompt)
        st.session_state.messages.append({"role": "user", "text": prompt})
        st.session_state.messages.append({"role": "assistant", "text": reply.text, "analysis": reply.analysis})
        st.rerun()


# ---------------------------------------------------------------- analytics page
def count_chart(series: pd.Series, label: str) -> None:
    counts = series.value_counts().rename_axis(label).reset_index(name="Messages")
    st.bar_chart(counts, x=label, y="Messages", color=BAR_COLOR, horizontal=True, sort="-Messages",
                 height=max(160, 34 * len(counts)))


def analytics_page() -> None:
    st.title("📊 Analytics dashboard")
    st.caption("Calculated from the conversations logged in the local SQLite database "
               f"({config.DATABASE_PATH.relative_to(config.BASE_DIR)}).")
    database = load_database()
    logs = pd.DataFrame(database.fetch_logs())
    tickets = pd.DataFrame(database.fetch_tickets())

    if logs.empty:
        st.info("No conversations have been logged yet. Chat with the bot first.")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customer messages", len(logs))
    col2.metric("Chat sessions", logs["session_id"].nunique())
    col3.metric("Fallback rate", f"{(logs['action'] == 'fallback').mean():.0%}",
                help="Messages the bot could not answer")
    col4.metric("Support tickets", len(tickets))

    left, right = st.columns(2)
    with left:
        st.subheader("Intents")
        count_chart(logs["final_intent"].map(display_name), "Intent")
    with right:
        st.subheader("Sentiment")
        count_chart(logs["sentiment"].str.title(), "Sentiment")
        st.subheader("How messages were answered")
        count_chart(logs["action"].map(action_name), "Action")

    st.subheader("Support tickets")
    if tickets.empty:
        st.caption("No tickets yet.")
    else:
        st.dataframe(tickets[["ticket_id", "created_at", "reason", "intent", "order_id", "sentiment",
                              "last_message", "status"]], hide_index=True)

    st.subheader("Recent messages")
    recent = logs[["timestamp", "user_message", "final_intent", "intent_confidence", "sentiment", "action",
                   "faq_id", "faq_score"]].head(50).copy()
    recent["final_intent"] = recent["final_intent"].map(display_name)
    recent["action"] = recent["action"].map(action_name)
    st.dataframe(recent, hide_index=True, column_config={
        "intent_confidence": st.column_config.NumberColumn("Intent confidence", format="%.2f"),
        "faq_score": st.column_config.NumberColumn("FAQ similarity", format="%.2f"),
    })

    with st.expander("Danger zone"):
        if st.button("Delete all chat logs and tickets", type="primary"):
            database.clear()
            st.rerun()


# ---------------------------------------------------------------- model performance page
def algorithm_table(task_metrics: dict) -> pd.DataFrame:
    rows = []
    for key, m in task_metrics["algorithms"].items():
        rows.append({
            "Algorithm": m["name"] + ("  (selected)" if key == task_metrics["selected_algorithm"] else ""),
            "CV macro F1": f"{m['cv_f1_macro_mean']:.3f} ± {m['cv_f1_macro_std']:.3f}",
            "Test accuracy": f"{m['test_accuracy']:.3f}",
            "Precision": f"{m['test_precision_macro']:.3f}",
            "Recall": f"{m['test_recall_macro']:.3f}",
            "F1": f"{m['test_f1_macro']:.3f}",
        })
    return pd.DataFrame(rows)


def class_report_table(report: dict) -> pd.DataFrame:
    rows = [{"Class": display_name(label), "Precision": v["precision"], "Recall": v["recall"],
             "F1": v["f1-score"], "Support": int(v["support"])}
            for label, v in report.items() if isinstance(v, dict) and label not in ("macro avg", "weighted avg")]
    return pd.DataFrame(rows).round(3)


def model_page() -> None:
    st.title("🧪 Model performance")
    if not config.METRICS_PATH.exists():
        st.info("No evaluation results yet. Run `python train.py`.")
        return
    with open(config.METRICS_PATH, encoding="utf-8") as f:
        metrics = json.load(f)
    st.caption(f"Results generated by train.py on {metrics['generated_at']}. Models are compared with "
               f"{config.CV_FOLDS}-fold cross-validation on the training split and evaluated on a held-out "
               f"{config.TEST_SIZE:.0%} test split.")

    for task, title in (("intent", "Intent classification"), ("sentiment", "Sentiment analysis")):
        m = metrics[task]
        st.header(title)
        st.write(f"Dataset: `{m['dataset']}` - {m['n_samples']} sentences "
                 f"({m['n_train']} training / {m['n_test']} testing), {len(m['class_distribution'])} classes.")
        st.dataframe(algorithm_table(m), hide_index=True)

        st.markdown("**Per-class results (selected model, test set)**")
        report = class_report_table(m["classification_report"])
        st.dataframe(report, hide_index=True, height=36 * (len(report) + 1) + 3)
        image = config.BASE_DIR / m["confusion_matrix_image"]
        if image.exists():
            st.image(str(image), caption="Confusion matrix (test set)", width=820)

        if task == "intent":
            st.markdown("**Confidence threshold analysis**")
            st.caption("Answered = share of in-domain test questions whose confidence passes the threshold. "
                       "Out-of-scope rejected = share of unrelated questions (data/out_of_scope.csv) "
                       f"below the threshold. The chatbot uses {m['configured_threshold']:.2f}.")
            table = pd.DataFrame(m["threshold_analysis"])
            table = table.rename(columns={
                "threshold": "Threshold", "in_domain_answered": "Answered",
                "accuracy_when_answered": "Accuracy when answered",
                "in_domain_correct_and_answered": "Correct and answered",
                "out_of_scope_rejected": "Out-of-scope rejected"})
            st.dataframe(table, hide_index=True, column_config={
                c: st.column_config.NumberColumn(c, format="percent") for c in table.columns if c != "Threshold"})
            e2e = m.get("end_to_end_out_of_scope")
            if e2e:
                st.write(f"End-to-end: **{e2e['fallback_rate']:.0%}** of {e2e['n_queries']} out-of-scope "
                         "questions received a fallback reply from the complete chatbot, because an FAQ "
                         "answer also needs a high enough cosine similarity.")

    st.divider()
    if st.button("Retrain models now", icon="🔁"):
        from src.training import train_all

        with st.spinner("Training and evaluating models..."):
            train_all(verbose=False)
        st.cache_resource.clear()
        st.session_state.pop("bot", None)
        st.success("Models retrained. The chat has been restarted with the new models.")
        st.rerun()


# ---------------------------------------------------------------- navigation
PAGES = {"💬 Chat": chat_page, "📊 Analytics": analytics_page, "🧪 Model performance": model_page}

with st.sidebar:
    st.title(config.STORE_NAME)
    page = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.divider()

PAGES[page]()
