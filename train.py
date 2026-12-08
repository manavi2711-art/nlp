"""
Train the intent classifier and the sentiment analyser.

Usage (from the project folder):
    python train.py

Outputs:
    models/intent_model.joblib, models/sentiment_model.joblib
    reports/metrics.json and confusion-matrix images
"""
from src.training import train_all

if __name__ == "__main__":
    train_all(verbose=True)
