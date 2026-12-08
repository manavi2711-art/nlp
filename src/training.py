"""
Model training and evaluation.

For each task (intent classification and sentiment analysis):

1. Load the labelled CSV dataset and preprocess every sentence.
2. Split into training (80 %) and testing (20 %) sets, stratified by label.
3. Compare Logistic Regression and Multinomial Naive Bayes using 5-fold
   cross-validation on the training set (macro F1).
4. Evaluate both on the held-out test set: accuracy, precision, recall, F1,
   classification report and confusion matrix.
5. Pick the algorithm with the best cross-validation score, retrain it on the
   full dataset and save it to models/.

For the intent model, a threshold analysis also shows how the confidence
threshold trades off answering in-domain questions against rejecting
out-of-scope ones (data/out_of_scope.csv).

Run from the project root:  python train.py
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")  # save figures without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src import config
from src.preprocessing import TextPreprocessor
from src.text_classifier import ALGORITHMS, TfidfTextClassifier, build_pipeline

# Single-hue sequential ramp (light = few, dark = many) for confusion matrices.
SEQUENTIAL_BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"

THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def load_dataset(path: Path, label_column: str) -> Tuple[List[str], List[str]]:
    df = pd.read_csv(path).dropna(subset=["text", label_column])
    df = df.drop_duplicates(subset=["text"])
    return df["text"].astype(str).tolist(), df[label_column].astype(str).tolist()


def plot_confusion_matrix(y_true, y_pred, labels: List[str], title: str, path: Path) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    display_labels = [config.INTENT_DISPLAY_NAMES.get(l, l.title()) for l in labels]
    size = max(5.0, 0.62 * len(labels) + 2.5)

    fig, ax = plt.subplots(figsize=(size + 1.2, size))
    image = ax.imshow(matrix, cmap=SEQUENTIAL_BLUES, vmin=0)
    ax.set_xticks(range(len(labels)), display_labels, rotation=45, ha="right", fontsize=9, color=TEXT_PRIMARY)
    ax.set_yticks(range(len(labels)), display_labels, fontsize=9, color=TEXT_PRIMARY)
    ax.set_xlabel("Predicted label", color=TEXT_SECONDARY)
    ax.set_ylabel("True label", color=TEXT_SECONDARY)
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=12, pad=12, loc="left")

    # Thin white gaps between cells; counts written on every non-empty cell.
    ax.set_xticks(np.arange(-0.5, len(labels)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    threshold = matrix.max() / 2 if matrix.max() else 1
    for i in range(len(labels)):
        for j in range(len(labels)):
            if matrix[i, j]:
                ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=9,
                        color="white" if matrix[i, j] > threshold else TEXT_PRIMARY)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(labelsize=8, colors=TEXT_SECONDARY, length=0)
    colorbar.set_label("Number of test sentences", color=TEXT_SECONDARY, fontsize=9)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_algorithms(X_train, X_test, y_train, y_test) -> dict:
    """Cross-validate and test every algorithm; returns metrics per algorithm."""
    folds = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    results = {}
    for algorithm, name in ALGORITHMS.items():
        cv_scores = cross_val_score(build_pipeline(algorithm), X_train, y_train, cv=folds, scoring="f1_macro")
        model = TfidfTextClassifier(algorithm).fit(X_train, y_train)
        y_pred = model.predict(X_test)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
        results[algorithm] = {
            "name": name,
            "cv_f1_macro_mean": round(float(cv_scores.mean()), 4),
            "cv_f1_macro_std": round(float(cv_scores.std()), 4),
            "test_accuracy": round(accuracy_score(y_test, y_pred), 4),
            "test_precision_macro": round(float(precision), 4),
            "test_recall_macro": round(float(recall), 4),
            "test_f1_macro": round(float(f1), 4),
            "_model": model,
            "_y_pred": y_pred,
        }
    return results


def threshold_analysis(model: TfidfTextClassifier, X_test, y_test, ood_processed) -> List[dict]:
    """Effect of the intent confidence threshold on in-domain and out-of-scope queries."""
    def top_prediction(text):
        if model.count_known_terms(text) == 0:
            return None, 0.0
        return model.predict_proba(text)[0]

    in_domain = [top_prediction(t) + (true,) for t, true in zip(X_test, y_test)]
    out_scope = [top_prediction(t)[1] for t in ood_processed]
    rows = []
    for threshold in THRESHOLDS:
        accepted = [(pred, true) for pred, conf, true in in_domain if conf >= threshold]
        correct = sum(pred == true for pred, true in accepted)
        rows.append({
            "threshold": threshold,
            "in_domain_answered": round(len(accepted) / len(in_domain), 4),
            "accuracy_when_answered": round(correct / len(accepted), 4) if accepted else 0.0,
            "in_domain_correct_and_answered": round(correct / len(in_domain), 4),
            "out_of_scope_rejected": round(sum(c < threshold for c in out_scope) / len(out_scope), 4),
        })
    return rows


def train_task(task: str, data_path: Path, label_column: str, model_path: Path,
               preprocessor: TextPreprocessor, verbose: bool = True) -> dict:
    texts, labels = load_dataset(data_path, label_column)
    processed = preprocessor.preprocess_many(texts)
    X_train, X_test, y_train, y_test = train_test_split(
        processed, labels, test_size=config.TEST_SIZE, stratify=labels, random_state=config.RANDOM_STATE)

    results = evaluate_algorithms(X_train, X_test, y_train, y_test)
    best = max(results, key=lambda a: results[a]["cv_f1_macro_mean"])
    best_result = results[best]
    label_order = sorted(set(labels))

    plot_confusion_matrix(y_test, best_result["_y_pred"], label_order,
                          f"{task.title()} - {best_result['name']} (test set)",
                          config.REPORTS_DIR / f"{task}_confusion_matrix.png")
    report = classification_report(y_test, best_result["_y_pred"], output_dict=True, zero_division=0)

    summary = {
        "task": task,
        "dataset": str(data_path.relative_to(config.BASE_DIR)),
        "n_samples": len(texts),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "class_distribution": pd.Series(labels).value_counts().to_dict(),
        "algorithms": {a: {k: v for k, v in r.items() if not k.startswith("_")} for a, r in results.items()},
        "selected_algorithm": best,
        "classification_report": report,
        "confusion_matrix_image": f"reports/{task}_confusion_matrix.png",
    }
    if task == "intent":
        ood_texts = pd.read_csv(config.OUT_OF_SCOPE_PATH)["text"].astype(str).tolist()
        summary["threshold_analysis"] = threshold_analysis(
            best_result["_model"], X_test, y_test, preprocessor.preprocess_many(ood_texts))
        summary["configured_threshold"] = config.INTENT_CONFIDENCE_THRESHOLD

    # Final model: the selected algorithm retrained on all available data.
    final_model = TfidfTextClassifier(best).fit(processed, labels)
    final_model.save(model_path, metadata={
        "task": task,
        "algorithm": best,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "n_samples": len(texts),
        "labels": final_model.labels,
    })

    if verbose:
        _print_summary(summary)
    return summary


def _print_summary(summary: dict) -> None:
    print(f"\n=== {summary['task'].upper()} MODEL  ({summary['n_samples']} sentences: "
          f"{summary['n_train']} train / {summary['n_test']} test) ===")
    print(f"{'Algorithm':<26}{'CV F1':>10}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}")
    for algorithm, r in summary["algorithms"].items():
        marker = "  <- selected" if algorithm == summary["selected_algorithm"] else ""
        print(f"{r['name']:<26}{r['cv_f1_macro_mean']:>10.3f}{r['test_accuracy']:>10.3f}"
              f"{r['test_precision_macro']:>11.3f}{r['test_recall_macro']:>9.3f}{r['test_f1_macro']:>8.3f}{marker}")
    if "threshold_analysis" in summary:
        print("\nConfidence threshold analysis (intent model):")
        print(f"{'Threshold':>10}{'Answered':>10}{'Acc. answered':>15}{'OOS rejected':>14}")
        for row in summary["threshold_analysis"]:
            print(f"{row['threshold']:>10.2f}{row['in_domain_answered']:>10.1%}"
                  f"{row['accuracy_when_answered']:>15.1%}{row['out_of_scope_rejected']:>14.1%}")


def end_to_end_out_of_scope_check(verbose: bool = True) -> dict:
    """Send every out-of-scope query through the complete chatbot.

    The classifier threshold is only the first guard; an FAQ answer also needs
    enough cosine similarity. This measures how often the *whole system* gives
    a fallback reply instead of an unrelated answer.
    """
    import tempfile

    from src.chatbot import CustomerSupportBot, NLPEngine
    from src.database import SupportDatabase

    queries = pd.read_csv(config.OUT_OF_SCOPE_PATH)["text"].astype(str).tolist()
    with tempfile.TemporaryDirectory() as tmp:
        bot = CustomerSupportBot(NLPEngine.load(auto_train=False), SupportDatabase(Path(tmp) / "eval.db"))
        actions = []
        for query in queries:
            bot.reset()  # every query is the first message of a new chat
            actions.append(bot.respond(query).action)
    counts = pd.Series(actions).value_counts().to_dict()
    result = {
        "n_queries": len(queries),
        "fallback_rate": round(counts.get("fallback", 0) / len(queries), 4),
        "actions": counts,
    }
    if verbose:
        print(f"\nEnd-to-end check: {result['fallback_rate']:.0%} of {len(queries)} out-of-scope "
              f"queries received a fallback reply. Actions: {counts}")
    return result


def train_all(verbose: bool = True) -> dict:
    """Train and evaluate both models; write reports/metrics.json."""
    preprocessor = TextPreprocessor()
    metrics = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "intent": train_task("intent", config.INTENT_DATA_PATH, "intent", config.INTENT_MODEL_PATH,
                             preprocessor, verbose),
        "sentiment": train_task("sentiment", config.SENTIMENT_DATA_PATH, "sentiment",
                                config.SENTIMENT_MODEL_PATH, preprocessor, verbose),
    }
    metrics["intent"]["end_to_end_out_of_scope"] = end_to_end_out_of_scope_check(verbose)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    if verbose:
        print(f"\nModels saved to {config.MODELS_DIR}")
        print(f"Reports saved to {config.REPORTS_DIR}")
    return metrics
