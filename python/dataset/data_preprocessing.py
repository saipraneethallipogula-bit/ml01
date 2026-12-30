"""Prepare physics-based training features for KOI candidate classification."""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from dataset.fetch_dataset import fetch_dataset


TARGET = "koi_disposition"
FEATURES = [
    "koi_period", "koi_time0bk", "koi_impact", "koi_duration",
    "koi_depth", "koi_model_snr", "koi_steff", "koi_slogg",
    "koi_smet", "koi_srad", "koi_smass", "koi_kepmag",
]


def preprocess_data(dataset_path: Path | str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return scaled X_train and binary y_train; keep the 20% test split untouched."""
    path = Path(dataset_path) if dataset_path else fetch_dataset()
    data = pd.read_csv(path).dropna(subset=[TARGET])
    data = data.loc[data[TARGET].isin(["CANDIDATE", "FALSE POSITIVE", "CONFIRMED"])]

    y = data[TARGET].eq("CANDIDATE").astype("int8")
    X = data.reindex(columns=FEATURES)

    X_train, _X_test, y_train, _y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train = X_train.copy()
    train = train.dropna(how="all")
    y_train = y_train.loc[train.index].to_frame(name="is_candidate")

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train = pd.DataFrame(
        scaler.fit_transform(imputer.fit_transform(train)),
        columns=train.columns,
        index=train.index,
    )
    return train, y_train


if __name__ == "__main__":
    X_train, y_train = preprocess_data()
    print(f"Training features: {X_train.shape}")
    print(f"Training targets: {y_train.shape}")
