"""Preprocess the shared NASA KOI DataFrame and save model-ready artifacts.

When invoked by main.py, raw_data is supplied from its single NASA API request.
Running this file independently still fetches the dataset itself.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from eda import CLASSES, TARGET, load_data, screen_columns

HERE = Path(__file__).resolve().parent
MIN_SKEW = 1


def build_preprocessor(x):
    """Median fill and scaling for all columns, plus a log step for skewed ones."""
    skewed = [c for c in x.columns if x[c].min() > 0 and x[c].skew() > MIN_SKEW]
    others = [c for c in x.columns if c not in skewed]
    log_steps = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
        StandardScaler(),
    )
    plain_steps = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    preprocessor = ColumnTransformer(
        [("log", log_steps, skewed), ("plain", plain_steps, others)],
        verbose_feature_names_out=False,
    )
    return preprocessor.set_output(transform="pandas")


def preprocess(output_dir, raw_data=None):
    """Preprocess supplied raw data, fetching from NASA only if none was supplied."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _, data = load_data(raw_data)
    target = data[TARGET].map(CLASSES)
    train, test, target_train, target_test = train_test_split(
        data, target, test_size=0.2, random_state=42, stratify=target
    )

    _, features = screen_columns(train, target_train)
    feature_test = test[features]
    preprocessor = build_preprocessor(train[features])
    feature_train = preprocessor.fit_transform(train[features])

    outputs = {
        "feature_train": feature_train,
        "target_train": target_train,
        "feature_test": feature_test,
        "target_test": target_test,
    }
    for name, frame in outputs.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
        print(f"{name}: {frame.shape}")
    joblib.dump(preprocessor, output_dir / "preprocessor.joblib")
    print(f"Saved in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch and preprocess the NASA KOI table")
    parser.add_argument("--output", default=HERE, help="output folder for processed data")
    args = parser.parse_args()
    preprocess(args.output)
