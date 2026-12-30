"""Run every trained model on the test features.

Input : Dataset/ (feature_test.csv, preprocessor.joblib) and Train/Models/
Output: predictions.csv (0 or 1) and scores.csv (for ROC-AUC), one column per model

Usage : python test.py [--data DIR] [--models DIR] [--output DIR]
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent


def test(data_dir, models_dir, output_dir):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    model_files = sorted(Path(models_dir).glob("*.joblib"))
    if not model_files:
        raise SystemExit(f"No models in {models_dir}. Run train.py first.")

    # Apply the steps fitted on the training data (nothing is refitted here)
    preprocessor = joblib.load(data_dir / "preprocessor.joblib")
    x = preprocessor.transform(pd.read_csv(data_dir / "feature_test.csv"))

    predictions, scores = {}, {}
    for path in model_files:
        model = joblib.load(path)
        name = path.stem
        predictions[name] = model.predict(x)
        # Higher score means more likely CANDIDATE
        if hasattr(model, "predict_proba"):
            scores[name] = model.predict_proba(x)[:, 1]
        else:
            scores[name] = model.decision_function(x)  # SVM
        print(f"{name}: {predictions[name].sum()} of {len(x)} predicted CANDIDATE")

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(predictions).to_csv(output_dir / "predictions.csv", index=False)
    pd.DataFrame(scores).to_csv(output_dir / "scores.csv", index=False)
    print(f"Saved in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict on the KOI test set")
    parser.add_argument("--data", default=HERE.parent / "Dataset", help="data folder")
    parser.add_argument("--models", default=HERE.parent / "Train" / "Models", help="model folder")
    parser.add_argument("--output", default=HERE, help="where to save predictions")
    args = parser.parse_args()
    test(args.data, args.models, args.output)
