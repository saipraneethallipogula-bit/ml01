"""Run the KOI machine-learning pipeline one stage at a time.

Run from the repository root with:
    python python/main.py
"""

from pathlib import Path

import pandas as pd

try:
    from .dataset.fetch_dataset import fetch_dataset
    from .dataset.data_preprocessing import prepare_datasets
    from .train import train_models
    from .inference import predict_test_data
    from .evaluation import evaluate_results
except ImportError:
    # Also support direct execution: python python/main.py
    from dataset.fetch_dataset import fetch_dataset
    from dataset.data_preprocessing import prepare_datasets
    from train import train_models
    from inference import predict_test_data
    from evaluation import evaluate_results


PROCESSED_DIR = Path(__file__).resolve().parent / "dataset" / "processed_dataset"


def ask_to_continue(completed_step: str) -> bool:
    """Ask whether the user wants to run the next pipeline stage."""
    while True:
        answer = input(
            f"\nCompleted: {completed_step}. Proceed to the next step? [y/n]: "
        ).strip().lower()

        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            print("Pipeline stopped by user.")
            return False

        print("Please enter 'y' or 'n'.")


def run_evaluation(predictions: pd.DataFrame) -> pd.DataFrame:
    """Attach held-out targets to predictions, then calculate model metrics."""
    target_path = PROCESSED_DIR / "y_test.csv"
    y_test = pd.read_csv(target_path, index_col=0).squeeze("columns")

    results = predictions.copy()
    results["actual"] = results["row_id"].map(y_test)

    if results["actual"].isna().any():
        raise ValueError("Some inference rows could not be matched to y_test.")

    metrics = evaluate_results(results)
    print("\nEvaluation metrics:")
    print(metrics.to_string(index=False))
    return metrics


def main() -> None:
    """Execute each pipeline stage in order, with user confirmation between stages."""
    print("Step 1/5: Fetching the NASA KOI dataset...")
    dataset_path = fetch_dataset()
    print(f"Dataset ready: {dataset_path}")
    if not ask_to_continue("dataset fetching"):
        return

    print("\nStep 2/5: Preprocessing and splitting the dataset...")
    prepare_datasets(dataset_path)
    if not ask_to_continue("data preprocessing"):
        return

    print("\nStep 3/5: Training the machine-learning models...")
    train_models()
    if not ask_to_continue("model training"):
        return

    print("\nStep 4/5: Running inference on the test features...")
    predictions = predict_test_data()
    print(f"Generated {len(predictions)} prediction rows.")
    if not ask_to_continue("inference"):
        return

    print("\nStep 5/5: Evaluating model predictions...")
    run_evaluation(predictions)
    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
