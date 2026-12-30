"""Run the full pipeline, sharing one NASA dataset fetch between dataset steps.

Usage: python main.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "Dataset"
sys.path.insert(0, str(DATASET_DIR))

from nasa_data import fetch_koi_data
from eda import run_eda
from data_preprocessing import preprocess

STEPS = [
    "Exploratory data analysis",
    "Data preprocessing",
    "Train/train.py",
    "Test/test.py",
    "Evaluation/evaluate.py",
    "Evaluation/compare.py",
]


def main():
    print("\\n>>> Fetching the NASA dataset once for this pipeline run...", flush=True)
    raw_data = fetch_koi_data()

    print(f"\\n>>> Step 1/{len(STEPS)}: {STEPS[0]}", flush=True)
    run_eda(raw_data)

    answer = input("\\nProceed to next step? (yes/no) ").strip().lower()
    if answer != "yes":
        print("Stopped.")
        return

    print(f"\\n>>> Step 2/{len(STEPS)}: {STEPS[1]}", flush=True)
    preprocess(DATASET_DIR, raw_data)

    remaining_steps = STEPS[2:]
    for number, step in enumerate(remaining_steps, start=3):
        answer = input("\\nProceed to next step? (yes/no) ").strip().lower()
        if answer != "yes":
            print("Stopped.")
            return

        print(f"\\n>>> Step {number}/{len(STEPS)}: {step}", flush=True)
        if subprocess.run([sys.executable, str(ROOT / step)]).returncode != 0:
            sys.exit(f"{step} failed. Pipeline stopped.")

    print("\\nPipeline complete.")


if __name__ == "__main__":
    main()
