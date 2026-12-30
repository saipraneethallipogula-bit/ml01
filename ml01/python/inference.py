"""Generate held-out predictions using saved models and validation-tuned thresholds."""
from pathlib import Path
import json
import joblib
import pandas as pd

try:
    from .dataset.data_preprocessing import load_test_features
except ImportError:
    from dataset.data_preprocessing import load_test_features

MODEL_DIR = Path(__file__).resolve().parent / "models"
RESULT_DIR = Path(__file__).resolve().parent / "evaluation_results"

def predict_test_data():
    """Predict using X_test only; do not load y_test in this module."""
    model_paths = sorted(MODEL_DIR.glob("*.joblib"))
    if not model_paths:
        raise FileNotFoundError("No saved models found. Run python/train.py first.")
    X_test, preprocessor = load_test_features()
    X_test = pd.DataFrame(
        preprocessor.transform(X_test), columns=X_test.columns, index=X_test.index
    )
    outputs = []
    for path in model_paths:
        if path.stem == "preprocessor":
            continue
        model = joblib.load(path)
        metadata_path = path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        threshold = float(metadata.get("threshold", 0.5))
        scores = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
        predicted = (scores >= threshold).astype("int8")
        outputs.append(pd.DataFrame({
            "model": path.stem, "predicted": predicted,
            "positive_score": scores, "threshold": threshold,
        }, index=X_test.index))
    if not outputs:
        raise FileNotFoundError("No classifier model files found.")
    predictions = pd.concat(outputs).rename_axis("row_id").reset_index()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(RESULT_DIR / "predictions.csv", index=False)
    return predictions

def main():
    predictions = predict_test_data()
    print(predictions.head())
    print(f"Saved {len(predictions)} prediction rows.")
    return predictions

if __name__ == "__main__":
    main()
