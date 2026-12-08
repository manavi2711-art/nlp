"""
One-time download of the language resources used by the project.

    python setup_resources.py

* NLTK: punkt / punkt_tab (tokenizer), stopwords, wordnet + omw-1.4 (lemmatizer)
* spaCy: en_core_web_sm (optional - adds statistical DATE / MONEY recognition;
  without it the rule-based entity extractor still works)
"""
import subprocess
import sys

from src.preprocessing import ensure_nltk_resources

if __name__ == "__main__":
    print("Downloading NLTK resources...")
    for package, ok in ensure_nltk_resources(quiet=False).items():
        print(f"  {package:<10} {'OK' if ok else 'FAILED'}")

    print("\nDownloading spaCy model en_core_web_sm (optional)...")
    result = subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    if result.returncode != 0:
        print("  Could not download en_core_web_sm - the chatbot will use rule-based NER only.")
    print("\nDone. Next: python train.py")
