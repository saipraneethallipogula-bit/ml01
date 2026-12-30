"""Compare every model with the dummy classifier and rank them.

Input : metrics.csv written by evaluate.py
Output: comparison and overall ranking printed in the terminal

Usage : python compare.py [--metrics FILE]
"""
import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SCORES = ["accuracy", "precision", "recall", "f1", "roc_auc"]
NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "svm": "Support Vector Machine (RBF)",
}


def compare(metrics_file):
    metrics = pd.read_csv(metrics_file, index_col="model")
    if "dummy" not in metrics.index:
        raise SystemExit("No dummy row in the metrics. Run train.py, test.py and evaluate.py.")
    dummy = metrics.loc["dummy"]
    models = metrics.drop("dummy")

    difference = models[SCORES] - dummy[SCORES]
    print("Dummy baseline:")
    print(dummy[SCORES].to_frame().T.round(4).to_string(index=False))
    print("\nDifference from the dummy (positive = better):")
    print(difference.round(4).to_string())

    # Rank 1 is best on each metric; the overall order uses the average rank
    ranks = models[SCORES].rank(ascending=False, method="min")
    ranking = models[SCORES].copy()
    ranking["average_rank"] = ranks.mean(axis=1)
    ranking["beats_dummy"] = (difference > 0).sum(axis=1).astype(str) + f"/{len(SCORES)}"
    ranking["missed_candidates"] = models["fn"]
    ranking["false_alarms"] = models["fp"]
    # Ties are settled by ROC-AUC, then F1
    ranking = ranking.sort_values(["average_rank", "roc_auc", "f1"],
                                  ascending=[True, False, False])
    ranking.index = [NAMES.get(m, m) for m in ranking.index]

    print("\nOverall ranking:")
    table = ranking.round(4)
    table.insert(0, "rank", range(1, len(table) + 1))
    print(table.to_string())

    print(f"\nBest overall: {ranking.index[0]}")
    print(f"Best F1: {NAMES.get(models['f1'].idxmax(), models['f1'].idxmax())}")
    print(f"Best ROC-AUC: {NAMES.get(models['roc_auc'].idxmax(), models['roc_auc'].idxmax())}")
    return ranking


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rank the KOI classifiers")
    parser.add_argument("--metrics", default=HERE / "metrics.csv", help="metrics file")
    args = parser.parse_args()
    compare(args.metrics)
