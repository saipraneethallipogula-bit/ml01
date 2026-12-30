# Comparative Evaluation of Classical Machine Learning Algorithms for Exoplanet Candidate Classification

This project compares classical machine-learning classifiers for distinguishing Kepler Objects of Interest (KOIs) labelled **CANDIDATE** and **FALSE POSITIVE** in the NASA Exoplanet Archive's Kepler Q1-Q17 DR25 delivery.

## Data source

The project does **not** store or require a local raw dataset. It fetches the latest available copy of the Q1-Q17 DR25 KOI table directly from the NASA Exoplanet Archive's public Table Access Protocol (TAP) service each time the EDA or preprocessing step runs.

- Archive: https://exoplanetarchive.ipac.caltech.edu/
- TAP endpoint: https://exoplanetarchive.ipac.caltech.edu/TAP/sync
- Table: `q1_q17_dr25_koi`
- Query: `SELECT * FROM q1_q17_dr25_koi`
- Output format: CSV

An internet connection is required. If NASA is unavailable, the fetch step stops with an explicit error instead of silently continuing with an empty dataset. The downloaded raw response is held in memory and is not written to the repository or local disk.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt
```

## Run the pipeline

```bash
python main.py
```

The pipeline runs one step at a time and asks before proceeding:

1. **EDA** — fetches the NASA table and reports data quality, class balance, feature distributions, correlations and feature screening.
2. **Preprocessing** — fetches the NASA table again, performs a stratified train/test split, fits imputation/log-transform/scaling on training data, and saves processed train/test files and the fitted preprocessor under `Dataset/`.
3. **Training** — trains a Dummy Classifier, Logistic Regression, Decision Tree, Random Forest and RBF Support Vector Machine.
4. **Testing** — applies the saved preprocessor to test features and generates predictions and decision scores.
5. **Evaluation** — calculates accuracy, precision, recall, F1, ROC-AUC and confusion-matrix counts.
6. **Comparison** — compares each model with the dummy baseline and ranks the classifiers.

Individual steps can also be run directly:

```bash
python Dataset/eda.py
python Dataset/data_preprocessing.py
python Train/train.py
python Test/test.py
python Evaluation/evaluate.py
python Evaluation/compare.py
```

The processed CSV files, trained model files and evaluation outputs are generated locally when the pipeline runs. They are derived artifacts, not a bundled raw dataset.

## Models and evaluation

The models are evaluated using accuracy, precision, recall, F1-score and ROC-AUC. The comparison also reports false alarms and missed candidates. The Dummy Classifier provides a baseline against which the trained models are compared.

## Scientific limitations

The target is the Exoplanet Archive's disposition label. Therefore, the classifiers learn to reproduce the archive's vetting decisions; they do not independently confirm the existence of exoplanets. KOIs associated with the same host star may not be statistically independent, so a group-aware evaluation by host star is a useful future improvement.

## Data citation

When using the archive data for research or publication, follow the NASA Exoplanet Archive citation guidance: https://exoplanetarchive.ipac.caltech.edu/docs/acknowledge.html
