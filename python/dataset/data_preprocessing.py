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
POSITIVE_LABEL = "CANDIDATE"
NEGATIVE_LABELS = {"FALSE POSITIVE", "CONFIRMED"}
FEATURES = [
    "koi_period", "koi_time0bk", "koi_impact", "koi_duration",
    "koi_depth", "koi_steff", "koi_slogg", "koi_smet",
    "koi_srad", "koi_smass", "koi_kepmag",
]

def _distribution(series, label):
    counts = series.value_counts(dropna=False)
    total = int(counts.sum())
    print(f"\\n{label} (n={total}):")
    for value, count in counts.items():
        print(f"  {value}: {int(count)} ({count / total:.2%})")
    if len(counts) >= 2:
        print(f"  majority/minority ratio: {counts.max() / counts.min():.2f}:1")

def prepare_datasets(dataset_path=None):
    """Report class counts, stratify split, fit preprocessing on train only."""
    path = Path(dataset_path) if dataset_path else fetch_dataset()
    raw = pd.read_csv(path)
    if TARGET not in raw:
        raise KeyError(f"Target column '{TARGET}' not found in {path}")
    _distribution(raw[TARGET], "Raw target distribution")

    data = raw.dropna(subset=[TARGET]).copy()
    data = data.loc[data[TARGET].isin(NEGATIVE_LABELS | {POSITIVE_LABEL})].copy()
    _distribution(data[TARGET], "Included target distribution")
    if data[TARGET].nunique() != 2:
        raise ValueError("Expected both CANDIDATE and non-candidate target classes.")

    X = data.reindex(columns=FEATURES)
    y = data[TARGET].eq(POSITIVE_LABEL).astype("int8").rename("is_candidate")
    _distribution(y.map({1: "CANDIDATE (1)", 0: "NON-CANDIDATE (0)"}), "Binary target distribution")

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train_raw = X_train_raw.dropna(axis=1, how="all")
    X_test_raw = X_test_raw.reindex(columns=X_train_raw.columns)
    preprocessor = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    X_train = pd.DataFrame(
        preprocessor.fit_transform(X_train_raw),
        columns=X_train_raw.columns, index=X_train_raw.index
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        "X_train": X_train, "y_train": y_train.to_frame(),
        "X_test": X_test_raw, "y_test": y_test.to_frame(),
    }.items():
        frame.to_csv(DATA_DIR / f"{name}.csv", index=True)
    joblib.dump(preprocessor, DATA_DIR / "preprocessor.joblib")

    _distribution(y_train, "Training target distribution")
    _distribution(y_test, "Testing target distribution")
    print(f"Saved split datasets and training-fitted preprocessor to {DATA_DIR}")
    return DATA_DIR

def load_training_data():
    X = pd.read_csv(DATA_DIR / "X_train.csv", index_col=0)
    y = pd.read_csv(DATA_DIR / "y_train.csv", index_col=0).squeeze("columns")
    return X, y

def load_test_features():
    return (
        pd.read_csv(DATA_DIR / "X_test.csv", index_col=0),
        joblib.load(DATA_DIR / "preprocessor.joblib"),
    )

if __name__ == "__main__":
    prepare_datasets()
