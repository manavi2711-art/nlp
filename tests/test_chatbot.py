"""End-to-end conversation tests for the chatbot."""


def test_order_status_multi_turn(bot):
    first = bot.respond("Where is my order?")
    assert first.action == "ask_order_id"
    second = bot.respond("ORD1024")
    assert second.action == "order_lookup"
    assert "ORD1024" in second.text and "shipped" in second.text


def test_bare_number_after_bot_asks_for_order_id(bot):
    bot.respond("Where is my order?")
    assert "ORD1024" in bot.respond("1024").text


def test_cancel_processing_order_updates_its_status(bot):
    reply = bot.respond("Cancel order ORD1002")
    assert reply.analysis["order_outcome"] == "cancelled_now"
    assert bot.respond("What is the status of ORD1002?").analysis["order_outcome"] == "Cancelled"


def test_shipped_order_cannot_be_cancelled(bot):
    assert bot.respond("Cancel order ORD1024").analysis["order_outcome"] == "already_shipped"


def test_cancelling_earlier_order_needs_confirmation(bot):
    bot.respond("Track ORD1002")
    assert bot.respond("I want to cancel it").action == "confirm_order"
    assert bot.respond("yes").analysis["order_outcome"] == "cancelled_now"


def test_topic_change_while_waiting_for_order_id(bot):
    bot.respond("Where is my order?")
    reply = bot.respond("What payment methods do you accept?")
    assert reply.analysis["final_intent"] == "payment_issues"
    assert bot.conversation.state.awaiting_slot is None


def test_bot_stops_asking_after_repeated_invalid_answers(bot):
    bot.respond("Where is my order?")
    assert bot.respond("I don't know").action == "reask_order_id"
    assert bot.respond("no idea").action == "slot_give_up"


def test_unknown_order_id(bot):
    assert bot.respond("Track ORD9999").action == "order_not_found"


def test_delivered_but_not_received_opens_ticket(bot, database):
    reply = bot.respond("My order ORD1001 shows delivered but I never received it")
    assert reply.analysis["order_outcome"] == "delivered_not_received"
    assert reply.analysis["ticket_id"] in reply.text
    assert len(database.fetch_tickets()) == 1


def test_human_agent_request_creates_ticket(bot, database):
    reply = bot.respond("I want to talk to a human")
    assert reply.action == "human_handoff"
    assert database.fetch_tickets()[0]["ticket_id"] == reply.analysis["ticket_id"]


def test_repeated_negative_messages_escalate(bot):
    replies = [bot.respond(t) for t in ["This is useless", "Worst service ever", "I am so angry"]]
    assert replies[-1].analysis["auto_escalated"]
    assert replies[-1].analysis["ticket_id"] in replies[-1].text


def test_negative_sentiment_gets_empathetic_reply(bot):
    reply = bot.respond("My payment failed and money got deducted, this is so frustrating")
    assert reply.analysis["sentiment"]["label"] == "negative"
    assert "talk to an agent" in reply.text


def test_out_of_scope_question_gets_fallback(bot):
    assert bot.respond("What is the capital of France?").action == "fallback"


def test_product_question_uses_catalogue(bot):
    reply = bot.respond("Is the bluetooth speaker in stock?")
    assert reply.action == "product_lookup"
    assert "out of stock" in reply.text


def test_entities_are_repeated_back(bot):
    reply = bot.respond("I forgot my password, my email is priya@example.com")
    assert "priya@example.com" in reply.text


def test_every_message_is_logged(bot, database):
    bot.respond("Hello")
    bot.respond("Where is my order?")
    logs = database.fetch_logs()
    assert len(logs) == 2
    assert logs[0]["final_intent"] == "order_status"


def test_empty_message(bot):
    assert bot.respond("   ").action == "empty_input"


def test_reset_clears_conversation(bot):
    bot.respond("Where is my order?")
    bot.reset()
    assert bot.conversation.state.awaiting_slot is None
    assert bot.conversation.history == []
