"""Run the whole pipeline, asking before each new step.

Usage : python main.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "Dataset/eda.py",
    "Dataset/data_preprocessing.py",
    "Train/train.py",
    "Test/test.py",
    "Evaluation/evaluate.py",
    "Evaluation/compare.py",
]


def main():
    for number, step in enumerate(STEPS, start=1):
        print(f"\n>>> Step {number}/{len(STEPS)}: {step}", flush=True)
        if subprocess.run([sys.executable, str(ROOT / step)]).returncode != 0:
            sys.exit(f"{step} failed. Pipeline stopped.")

        if number < len(STEPS):
            answer = input("\nProceed to next step? (yes/no) ").strip().lower()
            if answer != "yes":
                print("Stopped.")
                return

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
