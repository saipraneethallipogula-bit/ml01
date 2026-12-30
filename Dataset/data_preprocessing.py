"""Prepare model-ready train/test data and save the fitted transformer."""
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from data_utils import CLASSES, TARGET, load_data, screen_columns
from nasa_data import fetch_koi_data

HERE = Path(__file__).resolve().parent
RANDOM_STATE = 42
TEST_FRACTION = 0.2
MIN_SKEW = 1


def build_preprocessor(x):
    """Impute, log-transform positive skewed features, and scale all features."""
    skewed = [c for c in x.columns if x[c].min() > 0 and x[c].skew() > MIN_SKEW]
    plain = [c for c in x.columns if c not in skewed]

    numeric_pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    log_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
        StandardScaler(),
    )
    transformer = ColumnTransformer(
        [("log", log_pipeline, skewed), ("plain", numeric_pipeline, plain)],
        verbose_feature_names_out=False,
    )
    return transformer.set_output(transform="pandas")


def split_by_host(data, target):
    """Create an approximately 80/20 split without sharing host stars."""
    if "kepid" not in data or data["kepid"].isna().any():
        raise ValueError("A valid kepid is required for host-star-grouped splitting.")

    splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    train_idx, test_idx = next(splitter.split(data, target, groups=data["kepid"]))
    return data.iloc[train_idx], data.iloc[test_idx], target.iloc[train_idx], target.iloc[test_idx]


def preprocess(output_dir, raw_data=None):
    """Prepare data from a supplied NASA DataFrame or fetch it when run alone."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_data = fetch_koi_data() if raw_data is None else raw_data
    data = load_data(raw_data)
    target = data[TARGET].map(CLASSES)
    train, test, target_train, target_test = split_by_host(data, target)

    _, features = screen_columns(train)
    if not features:
        raise ValueError("No usable numeric features remain after feature screening.")

    preprocessor = build_preprocessor(train[features])
    feature_train = preprocessor.fit_transform(train[features])
    feature_test = preprocessor.transform(test[features])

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
    print(
        f"Saved preprocessing artifacts in {output_dir}. "
        f"Train hosts: {train['kepid'].nunique()}, "
        f"test hosts: {test['kepid'].nunique()}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the NASA KOI classification data")
    parser.add_argument("--output", default=HERE, help="output folder for processed data")
    args = parser.parse_args()
    preprocess(args.output)
