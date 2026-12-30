"""Generate predictions from saved models using only the testing features."""

from pathlib import Path

import joblib
import pandas as pd

try:
    from .dataset.data_preprocessing import load_test_features
except ImportError:
    from dataset.data_preprocessing import load_test_features


MODEL_DIR = Path(__file__).resolve().parent / "models"


def predict_test_data():
    """Return model predictions without loading testing targets."""
    model_paths = sorted(
        path for path in MODEL_DIR.glob("*.joblib")
        if path.stem != "preprocessor"
    )
    if not model_paths:
        raise FileNotFoundError("No saved models found. Run python/train.py first.")

    X_test, preprocessor = load_test_features()
    X_test = pd.DataFrame(
        preprocessor.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )

    predictions = []
    for path in model_paths:
        model = joblib.load(path)
        predictions.append(pd.DataFrame({
            "model": path.stem,
            "predicted": model.predict(X_test),
        }, index=X_test.index))

    return pd.concat(predictions).rename_axis("row_id").reset_index()


def main():
    predictions = predict_test_data()
    print(predictions.head())
    return predictions


if __name__ == "__main__":
    main()
