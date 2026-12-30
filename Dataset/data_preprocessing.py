"""Split the raw KOI table and preprocess the training features.

Input : the raw CSV (or a folder holding exactly one CSV)
Output: feature_train.csv, target_train.csv, feature_test.csv, target_test.csv
        and preprocessor.joblib (the steps fitted on the training data)

feature_test.csv is saved unprocessed. Before predicting, apply the saved steps:
    joblib.load("Dataset/preprocessor.joblib").transform(feature_test)

Usage : python data_preprocessing.py [--input PATH] [--output DIR]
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
MIN_SKEW = 1  # log-transform positive columns more skewed than this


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


def preprocess(input_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _, data = load_data(input_path)
    target = data[TARGET].map(CLASSES)
    train, test, target_train, target_test = train_test_split(
        data, target, test_size=0.2, random_state=42, stratify=target
    )

    # Columns are chosen from the training rows only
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
    parser = argparse.ArgumentParser(description="Split and preprocess the KOI table")
    parser.add_argument("--input", default=HERE / "raw_dataset", help="CSV file or folder")
    parser.add_argument("--output", default=HERE, help="output folder")
    args = parser.parse_args()
    preprocess(args.input, args.output)
