# Comparative Evaluation of Classical Machine Learning Algorithms for Exoplanet Candidate Classification

This project compares classical machine-learning classifiers for distinguishing Kepler Objects of Interest (KOIs) labelled **CANDIDATE** and **FALSE POSITIVE** in the NASA Exoplanet Archive's Kepler Q1-Q17 DR25 delivery.

## Data source

The project retrieves the Q1-Q17 DR25 KOI table from the NASA Exoplanet Archive's public Table Access Protocol (TAP) service.

- Archive: https://exoplanetarchive.ipac.caltech.edu/
- TAP endpoint: https://exoplanetarchive.ipac.caltech.edu/TAP/sync
- Table: `q1_q17_dr25_koi`
- Query: `SELECT * FROM q1_q17_dr25_koi`
- Output format: CSV

An internet connection is required. The raw response is held in memory and is not saved to disk. When the full pipeline is run through `main.py`, NASA is queried once and the same DataFrame is passed into preprocessing. Running `Dataset/data_preprocessing.py` independently performs its own single fetch.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt
```

## Run the pipeline

```bash
python main.py
```

The pipeline runs these steps in order and asks before each model-training/evaluation stage:

1. **Data preprocessing** — filters usable labels, performs a host-star-grouped train/test split, screens features using training data only, fits imputation/log-transformation/scaling on the training set, and saves the processed data and fitted transformer under `Dataset/`.
2. **Training** — trains a Dummy Classifier, Logistic Regression, Decision Tree, Random Forest and RBF Support Vector Machine.
3. **Testing** — applies the saved transformer to test features and generates predictions and decision scores.
4. **Evaluation** — calculates accuracy, precision, recall, F1, ROC-AUC and confusion-matrix counts.
5. **Comparison** — compares each model with the dummy baseline and ranks the classifiers.

Individual steps can also be run directly:

```bash
python Dataset/data_preprocessing.py
python Train/train.py
python Test/test.py
python Evaluation/evaluate.py
python Evaluation/compare.py
```

Processed CSV files, trained model files and evaluation outputs are generated locally when the pipeline runs. They are derived artifacts, not a bundled raw dataset.

## Models and evaluation

The models are evaluated using accuracy, precision, recall, F1-score and ROC-AUC. The comparison also reports false alarms and missed candidates. The Dummy Classifier provides a baseline against which the trained models are compared.

## Validation design

The train/test split is grouped by `kepid` using stratified group cross-validation. This prevents KOIs around the same host star from appearing in both partitions, reducing host-star information leakage. Feature screening and transformer fitting use training data only; the held-out test data is transformed with the fitted training transformer.

## Scientific limitations

The target is the Exoplanet Archive's disposition label. Therefore, the classifiers learn to reproduce the archive's vetting decisions; they do not independently confirm the existence of exoplanets. Grouped splitting reduces host-star overlap, but it does not eliminate every possible source of dataset bias.

## Data citation

When using the archive data for research or publication, follow the NASA Exoplanet Archive citation guidance: https://exoplanetarchive.ipac.caltech.edu/docs/acknowledge.html
