"""Run the complete classification pipeline.

Usage: python main.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "Dataset"
sys.path.insert(0, str(DATASET_DIR))

from nasa_data import fetch_koi_data
from data_preprocessing import preprocess

STEPS = [
    ("Training", "Train/train.py"),
    ("Testing", "Test/test.py"),
    ("Evaluation", "Evaluation/evaluate.py"),
    ("Model comparison", "Evaluation/compare.py"),
]


def main():
    print("\n>>> Fetching the NASA dataset once...", flush=True)
    raw_data = fetch_koi_data()

    print("\n>>> Step 1: Data preprocessing", flush=True)
    preprocess(DATASET_DIR, raw_data)

    for number, (name, script) in enumerate(STEPS, start=2):
        answer = input(f"\nProceed to {name.lower()}? (yes/no) ").strip().lower()
        if answer != "yes":
            print("Pipeline stopped.")
            return

        print(f"\n>>> Step {number}/{len(STEPS) + 1}: {name}", flush=True)
        result = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT)
        if result.returncode != 0:
            sys.exit(f"{script} failed. Pipeline stopped.")

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
