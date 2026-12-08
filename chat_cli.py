"""
Chat with the support bot in the terminal.

Usage (from the project folder):
    python chat_cli.py            # normal chat
    python chat_cli.py --debug    # also print the NLP analysis of every message

Commands inside the chat:  /reset  - start a new conversation,  /quit - exit
"""
import argparse
import re

from src.chatbot import CustomerSupportBot


def plain(text: str) -> str:
    """Remove markdown emphasis (**bold**, *italic*) for terminal output."""
    return re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", text)


def print_analysis(analysis: dict) -> None:
    intent, sentiment = analysis["intent"], analysis["sentiment"]
    entities = ", ".join(f"{e['label']}={e['value']}" for e in analysis["entities"]) or "none"
    faq = analysis.get("faq_match")
    print(f"   processed : {analysis['preprocessing']['processed_text']!r}")
    print(f"   intent    : {analysis['final_intent']} (model: {intent['predicted_intent']}, "
          f"confidence {intent['confidence']:.2f})")
    print(f"   sentiment : {sentiment['label']} ({sentiment['confidence']:.2f})")
    print(f"   entities  : {entities}")
    print(f"   action    : {analysis['action']}" + (f"  | FAQ {faq['faq_id']} score {faq['score']:.2f}" if faq else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description="Customer support chatbot (terminal version)")
    parser.add_argument("--debug", action="store_true", help="show the NLP analysis of each message")
    args = parser.parse_args()

    print("Loading models...")
    bot = CustomerSupportBot()
    print("Support assistant ready. Type /reset to start over or /quit to exit.\n")

    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in ("/quit", "/exit"):
            break
        if text.lower() == "/reset":
            bot.reset()
            print("-- new conversation --\n")
            continue
        if not text:
            continue
        reply = bot.respond(text)
        print(f"Bot: {plain(reply.text)}")
        if args.debug and reply.analysis:
            print_analysis(reply.analysis)
        print()


if __name__ == "__main__":
    main()
