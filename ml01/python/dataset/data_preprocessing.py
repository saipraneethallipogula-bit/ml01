"""Split the raw KOI dataset and save train/test datasets separately."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .fetch_dataset import fetch_dataset
except ImportError:
    from fetch_dataset import fetch_dataset


DATA_DIR = Path(__file__).resolve().parent / "processed_dataset"
TARGET = "koi_disposition"
FEATURES = [
    "koi_period", "koi_time0bk", "koi_impact", "koi_duration",
    "koi_depth", "koi_steff", "koi_slogg",
    "koi_smet", "koi_srad", "koi_smass", "koi_kepmag",
]


def prepare_datasets(dataset_path=None):
    """Split once, preprocess training features, and save all four datasets."""
    path = Path(dataset_path) if dataset_path else fetch_dataset()
    data = pd.read_csv(path).dropna(subset=[TARGET])
    data = data.loc[data[TARGET].isin(["CANDIDATE", "FALSE POSITIVE", "CONFIRMED"])]

    X = data.reindex(columns=FEATURES)
    y = data[TARGET].eq("CANDIDATE").astype("int8").rename("is_candidate")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Select usable columns using training data only; leave test values unscaled/unimputed.
    X_train = X_train.dropna(axis=1, how="all")
    X_test = X_test.reindex(columns=X_train.columns)

    preprocessor = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )
    X_train = pd.DataFrame(
        preprocessor.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        "X_train": X_train,
        "y_train": y_train.to_frame(),
        "X_test": X_test,
        "y_test": y_test.to_frame(),
    }.items():
        frame.to_csv(DATA_DIR / f"{name}.csv", index=True)

    joblib.dump(preprocessor, DATA_DIR / "preprocessor.joblib")
    print(f"Saved train/test datasets and preprocessor to {DATA_DIR}")


def load_training_data():
    """Load only the preprocessed training features and training targets."""
    X_train = pd.read_csv(DATA_DIR / "X_train.csv", index_col=0)
    y_train = pd.read_csv(DATA_DIR / "y_train.csv", index_col=0).squeeze("columns")
    return X_train, y_train


def load_test_features():
    """Load only raw testing features and the training-fitted preprocessor."""
    X_test = pd.read_csv(DATA_DIR / "X_test.csv", index_col=0)
    preprocessor = joblib.load(DATA_DIR / "preprocessor.joblib")
    return X_test, preprocessor


if __name__ == "__main__":
    prepare_datasets()
