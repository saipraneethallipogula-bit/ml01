"""Train the classifiers on the preprocessed training data.

Input : folder holding feature_train.csv and target_train.csv
Output: one .joblib file per model

Usage : python train.py [--data DIR] [--models DIR]
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
SEED = 42

MODELS = {
    "dummy": DummyClassifier(strategy="most_frequent"),  # baseline for compare.py
    "logistic_regression": LogisticRegression(max_iter=1000),
    "decision_tree": DecisionTreeClassifier(min_samples_leaf=5, random_state=SEED),
    "random_forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
    "svm": SVC(kernel="rbf"),
}


def train(data_dir, models_dir):
    data_dir, models_dir = Path(data_dir), Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    x = pd.read_csv(data_dir / "feature_train.csv")
    y = pd.read_csv(data_dir / "target_train.csv").squeeze("columns")
    print(f"Training on {x.shape[0]} rows, {x.shape[1]} features")

    for name, model in MODELS.items():
        model.fit(x, y)
        joblib.dump(model, models_dir / f"{name}.joblib")
        print(f"Saved {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the KOI classifiers")
    parser.add_argument("--data", default=HERE.parent / "Dataset", help="training data folder")
    parser.add_argument("--models", default=HERE / "Models", help="where to save the models")
    args = parser.parse_args()
    train(args.data, args.models)
