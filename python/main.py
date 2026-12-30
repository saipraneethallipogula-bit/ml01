"""Run the interactive five-stage NASA KOI machine-learning pipeline."""
from pathlib import Path
import pandas as pd
try:
    from .dataset.fetch_dataset import fetch_dataset
    from .dataset.data_preprocessing import prepare_datasets
    from .train import train_models
    from .inference import predict_test_data
    from .evaluation import evaluate_results
except ImportError:
    from dataset.fetch_dataset import fetch_dataset
    from dataset.data_preprocessing import prepare_datasets
    from train import train_models
    from inference import predict_test_data
    from evaluation import evaluate_results

PROCESSED_DIR = Path(__file__).resolve().parent / "dataset" / "processed_dataset"
RESULT_DIR = Path(__file__).resolve().parent / "evaluation_results"

def ask_to_continue(completed_step):
    while True:
        answer = input(f"\nCompleted: {completed_step}. Proceed to the next step? [y/n]: ").strip().lower()
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            print("Pipeline stopped by user.")
            return False
        print("Please enter 'y' or 'n'.")

def run_evaluation(predictions):
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv", index_col=0).squeeze("columns")
    results = predictions.copy()
    results["actual"] = results["row_id"].map(y_test)
    if results["actual"].isna().any():
        raise ValueError("Some inference rows could not be matched to y_test.")
    metrics = evaluate_results(results, RESULT_DIR)
    print("\nEvaluation metrics:")
    print(metrics.to_string(index=False))
    print(f"\nDetailed results saved to {RESULT_DIR}")
    return metrics

def main():
    print("Step 1/5: Fetching NASA KOI dataset...")
    dataset_path = fetch_dataset()
    print(f"Dataset ready: {dataset_path}")
    if not ask_to_continue("dataset fetching"): return
    print("\nStep 2/5: Diagnosing, splitting and preprocessing...")
    prepare_datasets(dataset_path)
    if not ask_to_continue("data preprocessing"): return
    print("\nStep 3/5: Training baseline, balanced and SMOTE variants...")
    train_models()
    if not ask_to_continue("model training"): return
    print("\nStep 4/5: Running inference with tuned thresholds...")
    predictions = predict_test_data()
    print(f"Generated {len(predictions)} prediction rows.")
    if not ask_to_continue("inference"): return
    print("\nStep 5/5: Evaluating held-out predictions...")
    run_evaluation(predictions)
    print("\nPipeline completed successfully.")

if __name__ == "__main__":
    main()
