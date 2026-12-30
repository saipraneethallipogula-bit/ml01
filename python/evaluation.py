"""Calculate classification metrics from the inference results DataFrame."""

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def evaluate_results(results: pd.DataFrame) -> pd.DataFrame:
    """Accept inference results and return one metrics row per model."""
    required = {"model", "actual", "predicted"}
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")

    rows = []
    for name, group in results.groupby("model", sort=True):
        rows.append({
            "model": name,
            "accuracy": accuracy_score(group["actual"], group["predicted"]),
            "precision": precision_score(group["actual"], group["predicted"], zero_division=0),
            "recall": recall_score(group["actual"], group["predicted"], zero_division=0),
            "f1_score": f1_score(group["actual"], group["predicted"], zero_division=0),
        })
    return pd.DataFrame(rows)
