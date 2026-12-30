"""Run all saved classifiers against the held-out KOI test split."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from .dataset.fetch_dataset import fetch_dataset
    from .evaluation import evaluate_results
except ImportError:
    from dataset.fetch_dataset import fetch_dataset
    from evaluation import evaluate_results


MODEL_DIR = Path(__file__).resolve().parent / "models"
TARGET = "koi_disposition"
FEATURES = [
    "koi_period", "koi_time0bk", "koi_impact", "koi_duration", "koi_depth",
    "koi_steff", "koi_slogg", "koi_smet", "koi_srad", "koi_smass", "koi_kepmag",
]


def get_test_data():
    """Recreate the deterministic split and apply train-fitted preprocessing."""
    data = pd.read_csv(fetch_dataset()).dropna(subset=[TARGET])
    data = data.loc[data[TARGET].isin(["CANDIDATE", "FALSE POSITIVE", "CONFIRMED"])]
    y = data[TARGET].eq("CANDIDATE").astype("int8").rename("actual")
    X_train, X_test, _, y_test = train_test_split(
        data.reindex(columns=FEATURES), y,
        test_size=0.2, random_state=42, stratify=y,
    )

    X_train = X_train.dropna(axis=1, how="all").dropna(how="all")
    X_test = X_test.reindex(columns=X_train.columns)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    X_test_scaled = scaler.transform(imputer.transform(X_test))
    return pd.DataFrame(X_test_scaled, columns=X_train.columns, index=X_test.index), y_test


def predict_test_data():
    """Return predictions from every saved model in one DataFrame."""
    model_paths = sorted(path for path in MODEL_DIR.glob("*.joblib") if path.stem != "preprocessor")
    if not model_paths:
        raise FileNotFoundError("No saved models found. Run python/train.py first.")

    X_test, y_test = get_test_data()
    frames = []
    for path in model_paths:
        model = joblib.load(path)
        frames.append(pd.DataFrame({
            "model": path.stem,
            "actual": y_test,
            "predicted": model.predict(X_test),
        }, index=X_test.index))
    return pd.concat(frames).rename_axis("row_id").reset_index()


def main():
    results = predict_test_data()
    print(results.head())
    print(evaluate_results(results).to_string(index=False))
    return results


if __name__ == "__main__":
    main()
