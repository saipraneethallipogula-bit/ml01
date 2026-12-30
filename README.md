# Comparative Evaluation of Classical Machine Learning Algorithms for Exoplanet Candidate Classification

This repository contains a modular machine-learning pipeline for classifying Kepler Objects of Interest (KOIs) using data from the NASA Exoplanet Archive. The pipeline is available in two equivalent execution formats:

- **Python scripts:** located in `ml01/python/`
- **Jupyter notebooks:** located in `ml01/jupyter_notebook/`

Both formats use the same pipeline stages and saved dataset/model files. The Python scripts are the source implementation; the notebooks contain corresponding code for interactive execution.

## 1. Project structure

```text
ml01/
├── python/
│   ├── main.py
│   ├── dataset/
│   │   ├── fetch_dataset.py
│   │   └── data_preprocessing.py
│   ├── train.py
│   ├── inference.py
│   └── evaluation.py
│
└── jupyter_notebook/
    ├── main.ipynb
    ├── fetch_dataset.ipynb
    ├── data_preprocessing.ipynb
    ├── train.ipynb
    ├── inference.ipynb
    └── evaluation.ipynb
```

The pipeline creates these data, model and evaluation directories when needed:

```text
ml01/python/
├── dataset/
│   ├── raw_dataset/
│   │   └── koi_dataset.csv
│   └── processed_dataset/
│       ├── X_train.csv
│       ├── y_train.csv
│       ├── X_test.csv
│       ├── y_test.csv
│       └── preprocessor.joblib
└── models/
    ├── <model_name>.joblib
    ├── <model_name>.json
    └── training_summary.json

evaluation_results/
├── predictions.csv
├── metrics.csv
├── confusion_matrices/
└── curves/
```

The raw dataset is downloaded once and cached. Subsequent runs reuse the non-empty cached CSV instead of repeatedly requesting the NASA API.

## 2. Requirements

- Python 3.10 or later
- Internet access for the first NASA dataset download
- Jupyter Notebook (only needed for notebook execution)

Required Python packages:

- pandas
- scikit-learn
- joblib
- notebook (for Jupyter execution)

## 3. Clone the repository

Open a terminal and run:

```bash
git clone https://github.com/saipraneethallipogula-bit/ml01.git
cd ml01
```

The commands below assume that the terminal is in the repository root (the directory containing this README and the `ml01/` folder).

## 4. Create and activate a virtual environment

Create the environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate it on Windows Command Prompt:

```bat
.venv\Scripts\activate.bat
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

If the `python` command is not available on Windows, use `py` in its place for the environment-creation command.

## 5. Install dependencies

With the virtual environment activated, run:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For Jupyter Notebook execution, also install:

```bash
python -m pip install notebook ipykernel
```

## 6. Run the complete Python pipeline

From the repository root, execute:

```bash
python ml01/python/main.py
```

The pipeline runs the following stages in order. After each completed stage, it asks whether to proceed. Enter `y` or `yes` to continue, or `n` or `no` to stop.

### Step 1 — Fetch the NASA KOI dataset

The script checks for:

```text
ml01/python/dataset/raw_dataset/koi_dataset.csv
```

- If a non-empty dataset file exists, it reuses the cached file.
- Otherwise, it downloads the NASA Exoplanet Archive cumulative KOI table and validates the response before saving it.

### Step 2 — Preprocess and split the dataset

The raw data is split into training and testing sets using:

- Test size: `0.2`
- Random state: `42`
- Stratification: target variable

The four datasets are saved separately:

- `X_train.csv`: training features after imputation and standardization
- `y_train.csv`: training target
- `X_test.csv`: testing features in their raw, unscaled form
- `y_test.csv`: testing target

The preprocessing pipeline fitted on the training features is saved as `preprocessor.joblib`. It contains the median imputer and standard scaler. The test features are not used to fit either preprocessing step.

### Step 3 — Train models

The training stage reads only `X_train.csv` and `y_train.csv`. Models are saved in:

```text
ml01/python/models/
```

The six configured algorithms are logistic regression, decision tree, random forest, gradient boosting, K-nearest neighbours, and support vector machine. Training creates baseline, class-weighted (where supported), and SMOTE variants. Each base algorithm receives a randomized 3-fold hyperparameter search using training data only.

To add or remove algorithms, edit the `ALGORITHMS` dictionary in `ml01/python/train.py`. Each entry maps a model name to a function that creates a fresh estimator.

### Step 4 — Run inference

Inference reads the raw `X_test.csv` and the saved `preprocessor.joblib`. It transforms the test features using the preprocessing parameters learned from the training data, then loads each saved model and generates predictions.

The inference module does not load `y_test.csv`.

### Step 5 — Evaluate predictions

The main pipeline joins predictions with `y_test.csv` using original row indices. It reports accuracy, precision, recall, F1, specificity, balanced accuracy, ROC-AUC and PR-AUC. It also saves confusion-matrix CSV files, precision-recall curves, ROC curves, predictions and a consolidated metrics CSV under `ml01/python/evaluation_results/`.

## 7. Run individual Python stages

You can run stages separately from the repository root. Run them in this order:

**1. Fetch the dataset**

```bash
python ml01/python/dataset/fetch_dataset.py
```

**2. Split and preprocess the dataset**

```bash
python ml01/python/dataset/data_preprocessing.py
```

**3. Train the configured models**

```bash
python ml01/python/train.py
```

**4. Generate test predictions**

```bash
python ml01/python/inference.py
```

**5. Evaluate predictions**

The evaluation module exposes an evaluation function. The main pipeline performs the required target join and calls it automatically. To run evaluation as part of the complete workflow, use:

```bash
python ml01/python/main.py
```

Do not run training before preprocessing has generated the training CSV files. Do not run inference before training has saved at least one model.

## 8. Run the Jupyter notebooks

### 8.1 Start Jupyter

Install the notebook dependencies if you have not already:

```bash
python -m pip install notebook ipykernel
```

From the repository root, start Jupyter Notebook:

```bash
python -m notebook
```

In the Jupyter file browser, open the `ml01/jupyter_notebook/` directory.

The notebook setup cells locate the matching `ml01/python/` source directory and configure Python import paths. Run the notebook cells from top to bottom. Keep the notebook kernel on the same virtual environment in which the project dependencies were installed.

### 8.2 Run the complete pipeline in one notebook

Open:

```text
ml01/jupyter_notebook/main.ipynb
```

Then:

1. Select the Python 3 kernel.
2. Choose **Kernel → Restart Kernel and Run All Cells** (or run each cell from top to bottom).
3. The pipeline fetches or reuses the dataset, preprocesses it, trains the models, runs inference, and evaluates the results.
4. Respond to the confirmation prompts in the notebook output when asked whether to continue to the next stage.

This notebook runs the same five stages in order. The interactive y/n confirmation prompts are available in the Python script; the notebook executes the stages sequentially.

### 8.3 Run each notebook separately

The individual notebooks correspond to the Python modules:

| Order | Notebook | Purpose |
|---|---|---|
| 1 | `fetch_dataset.ipynb` | Fetch or reuse the NASA KOI dataset |
| 2 | `data_preprocessing.ipynb` | Split data, preprocess training features, and save the four datasets |
| 3 | `train.ipynb` | Train and save the configured models |
| 4 | `inference.ipynb` | Transform test features and generate predictions |
| 5 | `evaluation.ipynb` | Calculate classification metrics and save plots and save plots |

For a complete separate-notebook run, open each notebook in the order above and execute its cells from top to bottom. Complete one notebook before opening the next. The first notebook downloads the dataset if it is not already cached; later runs reuse the cached file.

The evaluation notebook defines the evaluation function. To evaluate predictions interactively, first run inference and then prepare the evaluation input by joining predictions to the held-out targets using the original row index:

```python
import pandas as pd
from evaluation import evaluate_results

predictions = predict_test_data()

processed_dir = _python_root / "dataset" / "processed_dataset"
y_test = pd.read_csv(
    processed_dir / "y_test.csv",
    index_col=0
).squeeze("columns")

results = predictions.copy()
results["actual"] = results["row_id"].map(y_test)

if results["actual"].isna().any():
    raise ValueError("Some predictions could not be matched to test targets.")

metrics = evaluate_results(results)
display(metrics)
```

Run this evaluation cell after the evaluation notebook's setup and implementation cells. If the notebook kernel cannot resolve `evaluation` or `predict_test_data`, run the corresponding inference notebook first in the same kernel, or import the inference function with:

```python
from inference import predict_test_data
```

## 9. Important data-handling rules

The binary target is positive for `CANDIDATE` or `CONFIRMED`, and negative for `FALSE POSITIVE`. Preprocessing prints class counts and percentages for raw, included, training and testing populations. Confirmed planets are treated as positive outcomes rather than grouped with false positives.

The pipeline intentionally keeps training and testing data access separate:

| Stage | Training features | Training target | Testing features | Testing target |
|---|---:|---:|---:|---:|
| Preprocessing | Reads and transforms | Reads and saves | Splits and saves raw | Splits and saves |
| Training | Reads | Reads | Does not read | Does not read |
| Inference | Does not read | Does not read | Reads and transforms | Does not read |
| Evaluation | Does not read | Does not read | Uses predictions | Reads to calculate metrics |

The saved preprocessor is fitted only on training features. It is reused to transform testing features during inference. This avoids fitting preprocessing parameters on the held-out test data.

The CSV files preserve their original row indices. These indices are used to match predictions with the correct test targets during evaluation.

## 10. Generated files and reruns

Generated files are stored under `ml01/python/`, even when the pipeline is started from a notebook:

- Raw dataset: `ml01/python/dataset/raw_dataset/`
- Split datasets and fitted preprocessor: `ml01/python/dataset/processed_dataset/`
- Trained models: `ml01/python/models/`

To rerun the pipeline, execute the main Python script or main notebook again. The cached raw dataset is reused. Preprocessing regenerates the split datasets and preprocessor, and training overwrites model files with newly trained models using the current configuration.

If you change the feature list, target preparation, or preprocessing logic, rerun preprocessing before training and inference. If you change the model configuration, rerun training before inference.

## 11. Troubleshooting

**`ModuleNotFoundError` for pandas, scikit-learn, or joblib**

Activate the project virtual environment and install the dependencies from Section 5. In Jupyter, verify that the selected kernel uses that same environment.

**Jupyter cannot find the Python source directory**

Start Jupyter from the repository root, then open the notebooks under `ml01/jupyter_notebook/`. Run the notebook setup cell before the implementation cell.

**Inference reports that no saved models were found**

Run preprocessing and training first. Confirm that model files exist under `ml01/python/models/`.

**The NASA dataset download fails**

Check the internet connection and retry. The fetcher validates the downloaded response and does not replace the final dataset with an incomplete download.

**Evaluation cannot match predictions to actual targets**

Ensure that `X_test.csv` and `y_test.csv` were generated together by the same preprocessing run, and that the original row indices have been preserved.

---

## 12. Recommended execution order

For a standard end-to-end run, use either one of these approaches:

**Python:**

```bash
python ml01/python/main.py
```

**Jupyter:**

```bash
python -m notebook
```

Then open and run `ml01/jupyter_notebook/main.ipynb`.

Do not run both workflows simultaneously because they share the same generated datasets, preprocessor, and model output directories.
