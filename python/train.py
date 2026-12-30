"""Train configurable classifiers on the preprocessed KOI training data."""

from pathlib import Path

import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from .dataset.data_preprocessing import preprocess_data
except ImportError:  # Support: python python/train.py
    from dataset.data_preprocessing import preprocess_data


MODEL_DIR = Path(__file__).resolve().parent / "models"

# Add or remove entries here to control which algorithms are trained.
# Each value is a factory so every run gets a fresh, unfitted estimator.
ALGORITHMS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000, random_state=42),
    "decision_tree": lambda: DecisionTreeClassifier(random_state=42),
    "random_forest": lambda: RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "gradient_boosting": lambda: GradientBoostingClassifier(random_state=42),
    "knn": lambda: KNeighborsClassifier(),
    "svm": lambda: SVC(),
}


def train_models(algorithms=None):
    """Train selected classifiers and save each fitted model as a .joblib file."""
    X_train, y_train = preprocess_data()
    y_train = y_train.squeeze()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    selected = ALGORITHMS if algorithms is None else algorithms
    saved_models = {}

    for name, create_model in selected.items():
        model = create_model()
        model.fit(X_train, y_train)

        model_path = MODEL_DIR / f"{name}.joblib"
        joblib.dump(model, model_path)
        saved_models[name] = model_path
        print(f"Saved {name} to {model_path}")

    return saved_models


if __name__ == "__main__":
    train_models()
