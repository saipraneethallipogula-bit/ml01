"""Train configurable classifiers using only the saved training datasets."""

from pathlib import Path

import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from .dataset.data_preprocessing import load_training_data
except ImportError:
    from dataset.data_preprocessing import load_training_data


MODEL_DIR = Path(__file__).resolve().parent / "models"

# Add or remove entries here to select algorithms.
ALGORITHMS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000, random_state=42),
    "decision_tree": lambda: DecisionTreeClassifier(random_state=42),
    "random_forest": lambda: RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "gradient_boosting": lambda: GradientBoostingClassifier(random_state=42),
    "knn": lambda: KNeighborsClassifier(),
    "svm": lambda: SVC(),
}


def train_models(algorithms=None):
    """Train selected models from X_train and y_train only."""
    X_train, y_train = load_training_data()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    saved_models = {}

    for name, create_model in (ALGORITHMS if algorithms is None else algorithms).items():
        model = create_model()
        model.fit(X_train, y_train)
        model_path = MODEL_DIR / f"{name}.joblib"
        joblib.dump(model, model_path)
        saved_models[name] = model_path
        print(f"Saved {name} to {model_path}")

    return saved_models


if __name__ == "__main__":
    train_models()
