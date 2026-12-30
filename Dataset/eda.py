"""Exploratory data analysis for the Kepler KOI DR25 table.

Input : the raw CSV (or a folder holding exactly one CSV)
Output: a text EDA report printed in the terminal

Usage : python eda.py [--input PATH]
"""
import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TARGET = "koi_pdisposition"
CLASSES = {"FALSE POSITIVE": 0, "CANDIDATE": 1}
MAX_MISSING = 0.5      # drop columns with more than this share of missing values
MAX_CORR = 0.9         # drop one column of any pair more correlated than this

LEAKY = {
    "koi_score": "leakage: Robovetter confidence score",
    "koi_fpflag_nt": "leakage: vetting flag",
    "koi_fpflag_ss": "leakage: vetting flag",
    "koi_fpflag_co": "leakage: vetting flag",
    "koi_fpflag_ec": "leakage: vetting flag",
    "koi_disposition": "leakage: another disposition label",
    "kepler_name": "leakage: only named planets have one",
    "koi_comment": "leakage: explains the disposition",
    "koi_count": "leakage: counts planet candidates in the system",
}
BOOKKEEPING = {
    "rowid", "kepid", "kepoi_name", "koi_tce_plnt_num", "koi_tce_delivname",
    "koi_vet_stat", "koi_vet_date", "koi_disp_prov", "koi_parm_prov",
}


def load_data(path):
    """Read the CSV and keep only rows with a usable target."""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.csv"))
        if len(files) != 1:
            raise SystemExit(f"Expected one CSV in {path}, found {len(files)}. Use --input.")
        path = files[0]
    raw = pd.read_csv(path, comment="#")  # archive downloads start with # lines
    if TARGET not in raw.columns:
        raise SystemExit(f"Column '{TARGET}' not found in {path}")
    data = raw[raw[TARGET].isin(CLASSES)].reset_index(drop=True)
    return raw, data


def screen_columns(data, y):
    """Decide keep/drop for every column, using all usable rows."""
    verdict, candidates = {}, []
    for col in data.columns:
        if col == TARGET:
            verdict[col] = ("target", "label to predict")
        elif col in LEAKY:
            verdict[col] = ("drop", LEAKY[col])
        elif col in BOOKKEEPING:
            verdict[col] = ("drop", "identifier or bookkeeping")
        elif data[col].isna().mean() > MAX_MISSING:
            verdict[col] = ("drop", f"more than {MAX_MISSING:.0%} missing")
        elif data[col].nunique() <= 1:
            verdict[col] = ("drop", "constant")
        elif not pd.api.types.is_numeric_dtype(data[col]):
            verdict[col] = ("drop", "text column")
        else:
            candidates.append(col)

    # Spearman (rank) correlation is not distorted by the heavy skew in this data
    corr = data[candidates].corr(method="spearman").abs()
    kept = []
    for col in candidates:
        twin = next((k for k in kept if corr.loc[col, k] > MAX_CORR), None)
        if twin:
            verdict[col] = ("drop", f"redundant with {twin}")
        else:
            kept.append(col)
            verdict[col] = ("keep", "measurement")

    result = pd.DataFrame.from_dict(verdict, orient="index", columns=["decision", "reason"])
    result.index.name = "column"
    return result, kept


def section(title, *blocks):
    print(f"\n{'=' * 70}\n{title.upper()}\n{'=' * 70}")
    print("\n\n".join(blocks))


def strength(r):
    r = abs(r)
    return "strong" if r >= 0.5 else "moderate" if r >= 0.3 else "weak" if r >= 0.1 else "negligible"


def print_report(raw, data, verdict, features):
    y = data[TARGET].map(CLASSES)
    x = data[features]

    # 1. Overview
    types = raw.dtypes.astype(str).value_counts().to_string()
    section("1. Dataset overview",
            "Kepler Objects of Interest: one row per transit-like signal.\n"
            f"Rows: {raw.shape[0]} | Columns: {raw.shape[1]}\n"
            f"Rows analysed (CANDIDATE or FALSE POSITIVE): {len(data)}",
            f"Column types:\n{types}")

    # 2. Data quality
    missing = pd.DataFrame({"all %": data.isna().mean()})
    for name in CLASSES:
        missing[f"{name} %"] = data[data[TARGET] == name].isna().mean()
    missing = (missing[missing["all %"] > 0] * 100).round(1).sort_values("all %", ascending=False)
    constant = [c for c in data.columns if c != TARGET and data[c].nunique() == 1]
    quality = [f"Duplicate rows: {raw.duplicated().sum()}\n"
               f"Rows removed (no usable target): {len(raw) - len(data)}\n"
               f"Constant columns: {', '.join(constant) or 'none'}"]
    if "kepid" in data:
        quality[0] += f"\nStars with more than one KOI: {(data['kepid'].value_counts() > 1).sum()}"
    quality.append(f"Missing values:\n{missing.to_string()}" if len(missing) else "Missing values: none")
    section("2. Data quality", *quality)

    # 3. Target
    balance = data[TARGET].value_counts().to_frame("rows")
    balance["percent"] = (balance["rows"] / len(data) * 100).round(1)
    smallest = balance["percent"].min()
    level = ("fairly balanced" if smallest >= 40 else
             "moderately imbalanced" if smallest >= 20 else "highly imbalanced")
    section("3. Target variable",
            f"Target: {TARGET} (binary classification)", balance.to_string(),
            f"The classes are {level}.")

    # 4. Univariate analysis
    stats = x.describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    stats["skew"] = x.skew()
    skewed = stats.index[stats["skew"].abs() > 1].tolist()
    section("4. Univariate analysis", stats.map(lambda v: f"{v:.4g}").to_string(),
            f"Highly skewed (|skew| > 1): {', '.join(skewed) or 'none'}")

    # 5. Outliers
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    spread = 1.5 * (q3 - q1)
    outliers = (((x < q1 - spread) | (x > q3 + spread)).mean() * 100).round(1)
    outliers = outliers.sort_values(ascending=False)
    section("5. Outlier analysis (1.5 x IQR rule)", outliers.to_frame("outliers %").to_string(),
            "Outliers are kept: extreme values can be real and can signal false positives.")

    # 6. Features against the target
    compare = pd.DataFrame({f"median {name}": x[y == label].median()
                            for name, label in CLASSES.items()})
    compare["Spearman r"] = x.corrwith(y, method="spearman")
    compare = compare.loc[compare["Spearman r"].abs().sort_values(ascending=False).index]
    compare["strength"] = compare["Spearman r"].map(strength)
    section("6. Features against the target", compare.round(3).to_string(),
            "Positive r leans towards CANDIDATE, negative towards FALSE POSITIVE.")

    # 7. Multicollinearity
    redundant = verdict[verdict["reason"].str.startswith("redundant")]
    section("7. Correlation between features",
            "\n".join(f"{col}: {reason}" for col, reason in redundant["reason"].items())
            or f"No pair has |Spearman r| above {MAX_CORR}.")

    # 8. Feature selection
    kept = verdict.index[verdict["decision"] == "keep"]
    dropped = verdict[verdict["decision"] == "drop"]
    section("8. Feature selection",
            f"Keep ({len(kept)}): {', '.join(kept)}",
            f"Drop ({len(dropped)}):\n{dropped[['reason']].to_string()}")

    # 9. Key findings
    top = compare.head(3)
    findings = [f"- {len(data)} usable rows; the classes are {level}.",
                f"- {len(features)} features are usable; {len(dropped)} columns are dropped.",
                "- Strongest links with the target: "
                + ", ".join(f"{c} ({r:+.2f}, {strength(r)})" for c, r in top["Spearman r"].items()),
                f"- {len(skewed)} features are highly skewed.",
                f"- {int((x.isna().mean() > 0).sum())} kept feature(s) have missing values.",
                f"- Most outliers: {outliers.index[0]} ({outliers.iloc[0]}%)."]
    section("9. Key findings", "\n".join(findings))

    # 10. Next steps and limitations
    section("10. Preprocessing recommendations",
            "- Split first (stratified), then fit all preprocessing on the training set.\n"
            "- Fill missing values with the training median.\n"
            "- Log-transform skewed positive features and scale them for distance-based\n"
            "  and linear models. Apply the same fitted steps to the test set.\n"
            "- Compare models on precision, recall, F1 and ROC-AUC against a dummy classifier.")
    section("11. Limitations",
            "- The target is the Robovetter's disposition, so models learn to reproduce\n"
            "  that vetting decision. They do not independently confirm planets.\n"
            "- KOIs around the same star are not fully independent.\n"
            "- Correlations show association, not cause.")


def run_eda(input_path):
    raw, data = load_data(input_path)
    verdict, features = screen_columns(data, data[TARGET].map(CLASSES))
    if not features:
        raise SystemExit("No usable numeric features found.")
    print_report(raw, data, verdict, features)
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EDA for the Kepler KOI table")
    parser.add_argument("--input", default=HERE / "raw_dataset", help="CSV file or folder")
    args = parser.parse_args()
    run_eda(args.input)
