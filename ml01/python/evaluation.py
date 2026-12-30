"""Evaluate held-out predictions and save metrics, confusion matrices and curves."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)

RESULT_DIR = Path(__file__).resolve().parent / "evaluation_results"

def evaluate_results(results: pd.DataFrame, output_dir=None) -> pd.DataFrame:
    required = {"model", "actual", "predicted"}
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    out = Path(output_dir) if output_dir else RESULT_DIR
    (out / "confusion_matrices").mkdir(parents=True, exist_ok=True)
    (out / "curves").mkdir(parents=True, exist_ok=True)
    rows = []
    for name, group in results.groupby("model", sort=True):
        actual = group["actual"].astype(int)
        predicted = group["predicted"].astype(int)
        tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
        scores = group["positive_score"] if "positive_score" in group else None
        row = {
            "model": name,
            "accuracy": accuracy_score(actual, predicted),
            "precision": precision_score(actual, predicted, zero_division=0),
            "recall": recall_score(actual, predicted, zero_division=0),
            "f1_score": f1_score(actual, predicted, zero_division=0),
            "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
            "balanced_accuracy": balanced_accuracy_score(actual, predicted),
            "roc_auc": roc_auc_score(actual, scores) if scores is not None and actual.nunique() == 2 else float("nan"),
            "pr_auc": average_precision_score(actual, scores) if scores is not None else float("nan"),
            "true_negative": tn, "false_positive": fp,
            "false_negative": fn, "true_positive": tp,
        }
        rows.append(row)
        pd.DataFrame([[tn, fp], [fn, tp]], index=["actual_0", "actual_1"],
                     columns=["predicted_0", "predicted_1"]).to_csv(out / "confusion_matrices" / f"{name}.csv")
        if scores is not None and actual.nunique() == 2:
            precision, recall, _ = precision_recall_curve(actual, scores)
            plt.figure()
            plt.plot(recall, precision)
            plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"Precision-Recall: {name}")
            plt.tight_layout(); plt.savefig(out / "curves" / f"{name}_precision_recall.png"); plt.close()
            fpr, tpr, _ = roc_curve(actual, scores)
            plt.figure()
            plt.plot(fpr, tpr); plt.plot([0, 1], [0, 1], linestyle="--")
            plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
            plt.title(f"ROC: {name}"); plt.tight_layout()
            plt.savefig(out / "curves" / f"{name}_roc.png"); plt.close()
    metrics = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    return metrics
