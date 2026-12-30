"""Train baseline, class-weighted and SMOTE variants; tune thresholds on validation data."""
from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from .dataset.data_preprocessing import load_training_data
except ImportError:
    from dataset.data_preprocessing import load_training_data

MODEL_DIR = Path(__file__).resolve().parent / "models"
VALIDATION_SIZE = 0.2
RANDOM_STATE = 42
THRESHOLD_GRID = np.linspace(0.05, 0.95, 91)
SEARCH_ITERATIONS = 6
PARAMETER_SEARCH = {
    "logistic_regression": {"C": [0.01, 0.1, 1.0, 10.0]},
    "decision_tree": {"max_depth": [None, 5, 10, 20], "min_samples_split": [2, 5, 10]},
    "random_forest": {"n_estimators": [200, 300, 400], "max_depth": [None, 10, 20],
                      "min_samples_leaf": [1, 2, 4]},
    "gradient_boosting": {"n_estimators": [100, 150, 200], "learning_rate": [0.03, 0.05, 0.1],
                          "max_depth": [2, 3]},
    "knn": {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"]},
    "svm": {"C": [0.1, 1.0, 10.0], "gamma": ["scale", "auto"]},
}

# Add/remove base algorithms here. Every variant uses a fresh estimator.
ALGORITHMS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "decision_tree": lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
    "random_forest": lambda: RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
    "gradient_boosting": lambda: GradientBoostingClassifier(random_state=RANDOM_STATE),
    "knn": lambda: KNeighborsClassifier(n_neighbors=5),
    "svm": lambda: SVC(probability=True, random_state=RANDOM_STATE),
}

def _positive_scores(model, X):
    probabilities = model.predict_proba(X)
    classes = list(model.classes_)
    return probabilities[:, classes.index(1)]

def _best_threshold(y_true, scores):
    candidates = np.unique(np.concatenate([THRESHOLD_GRID, np.asarray(scores)]))
    evaluated = [(float(t), f1_score(y_true, scores >= t, zero_division=0)) for t in candidates]
    # On equal F1, prefer the threshold closest to the conventional 0.5.
    return max(evaluated, key=lambda item: (item[1], -abs(item[0] - 0.5)))[0]

def _balanced_sample_weights(y):
    counts = np.bincount(np.asarray(y, dtype=int))
    weights = {cls: len(y) / (len(counts) * count) for cls, count in enumerate(counts)}
    return np.asarray([weights[int(label)] for label in y])

def train_models(algorithms=None, include_smote=True):
    """Tune on a stratified validation split, then refit each variant on all training data."""
    X, y = load_training_data()
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=VALIDATION_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # Remove stale estimators/metadata so inference evaluates only this training run.
    for stale in list(MODEL_DIR.glob("*.joblib")) + list(MODEL_DIR.glob("*.json")):
        stale.unlink()
    factories = ALGORITHMS if algorithms is None else algorithms
    results = []

    for name, factory in factories.items():
        # Search only inside the training partition; the held-out test set is never used.
        search_space = PARAMETER_SEARCH.get(name, {})
        if search_space:
            search = RandomizedSearchCV(
                factory(), search_space, n_iter=SEARCH_ITERATIONS,
                scoring="f1", cv=3, random_state=RANDOM_STATE,
                n_jobs=-1, refit=True,
            )
            search.fit(X_fit, y_fit)
            best_params = search.best_params_
            best_cv_f1 = float(search.best_score_)
            print(f"{name}: best CV F1={best_cv_f1:.4f}; parameters={best_params}")
        else:
            # Custom algorithms without a declared search space remain supported.
            best_params = {}
            best_cv_f1 = None
            print(f"{name}: no hyperparameter search space configured; using defaults.")
        baseline = factory()
        baseline.set_params(**best_params)
        variants = [("baseline", baseline, "none")]
        weighted = factory()
        weighted.set_params(**best_params)
        if name in {"logistic_regression", "decision_tree", "random_forest", "svm"}:
            weighted.set_params(class_weight="balanced")
            variants.append(("balanced", weighted, "class_weight"))
        elif name == "gradient_boosting":
            variants.append(("balanced", clone(weighted), "sample_weight"))
        if include_smote:
            smote_estimator = factory()
            smote_estimator.set_params(**best_params)
            variants.append(("smote", smote_estimator, "smote"))

        for variant, estimator, strategy in variants:
            X_fit_variant, y_fit_variant = X_fit, y_fit
            if strategy == "smote":
                try:
                    from imblearn.over_sampling import SMOTE
                except ImportError as exc:
                    raise ImportError("SMOTE variants require imbalanced-learn. Install requirements.txt.") from exc
                minority_count = int(y_fit.value_counts().min())
                if minority_count < 2:
                    print(f"Skipping {name}/{variant}: too few minority samples for SMOTE.")
                    continue
                sampler = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(5, minority_count - 1))
                X_fit_variant, y_fit_variant = sampler.fit_resample(X_fit, y_fit)
            elif strategy == "sample_weight":
                estimator.fit(X_fit, y_fit, sample_weight=_balanced_sample_weights(y_fit))
            if strategy != "sample_weight":
                estimator.fit(X_fit_variant, y_fit_variant)

            scores = _positive_scores(estimator, X_val)
            threshold = _best_threshold(y_val.to_numpy(), scores)
            val_f1 = f1_score(y_val, scores >= threshold, zero_division=0)

            # Refit using all available training data. Validation/test data never enter this fit.
            final_model = clone(estimator)
            if strategy == "smote":
                from imblearn.over_sampling import SMOTE
                counts = y.value_counts()
                final_sampler = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(5, int(counts.min()) - 1))
                X_final, y_final = final_sampler.fit_resample(X, y)
                final_model.fit(X_final, y_final)
            elif strategy == "sample_weight":
                final_model.fit(X, y, sample_weight=_balanced_sample_weights(y))
            else:
                final_model.fit(X, y)

            model_name = f"{name}__{variant}"
            model_path = MODEL_DIR / f"{model_name}.joblib"
            metadata_path = MODEL_DIR / f"{model_name}.json"
            joblib.dump(final_model, model_path)
            metadata = {
                "model": model_name, "base_algorithm": name, "strategy": strategy,
                "threshold": float(threshold), "validation_f1": float(val_f1),
                "validation_size": VALIDATION_SIZE, "random_state": RANDOM_STATE,
                "positive_class": 1, "best_params": best_params,
                "best_cv_f1": best_cv_f1,
            }
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            results.append(metadata)
            print(f"Saved {model_name}; validation F1={val_f1:.4f}, threshold={threshold:.3f}")

    summary_path = MODEL_DIR / "training_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results

if __name__ == "__main__":
    train_models()
