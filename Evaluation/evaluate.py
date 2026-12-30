"""Score the test predictions of every model.

Input : Test/predictions.csv, Test/scores.csv and Dataset/target_test.csv
Output: metrics table printed in the terminal and saved as metrics.csv

Usage : python evaluate.py [--data DIR] [--results DIR] [--output DIR]
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

HERE = Path(__file__).resolve().parent


def evaluate(data_dir, results_dir, output_dir):
    results_dir, output_dir = Path(results_dir), Path(output_dir)
    y = pd.read_csv(Path(data_dir) / "target_test.csv").squeeze("columns")
    predictions = pd.read_csv(results_dir / "predictions.csv")
    scores = pd.read_csv(results_dir / "scores.csv")
    if not len(y) == len(predictions) == len(scores):
        raise SystemExit("Row counts differ. Run preprocessing, train and test again.")

    rows = {}
    for name in predictions.columns:
        predicted = predictions[name]
        tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        rows[name] = {
            "accuracy": accuracy_score(y, predicted),
            "precision": precision_score(y, predicted, zero_division=0),
            "recall": recall_score(y, predicted, zero_division=0),
            "f1": f1_score(y, predicted, zero_division=0),
            "roc_auc": roc_auc_score(y, scores[name]),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        }
    metrics = pd.DataFrame.from_dict(rows, orient="index")
    metrics.index.name = "model"

    print(f"Test rows: {len(y)} ({y.sum()} CANDIDATE, {len(y) - y.sum()} FALSE POSITIVE)\n")
    print(metrics.round(4).to_string())
    print("\ntn/tp = correct FALSE POSITIVE/CANDIDATE; "
          "fp = false alarm; fn = missed candidate")

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "metrics.csv")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the KOI classifiers")
    parser.add_argument("--data", default=HERE.parent / "Dataset", help="data folder")
    parser.add_argument("--results", default=HERE.parent / "Test", help="predictions folder")
    parser.add_argument("--output", default=HERE, help="where to save metrics.csv")
    args = parser.parse_args()
    evaluate(args.data, args.results, args.output)
