"""Shared label filtering and training-data feature screening."""
import pandas as pd

TARGET = "koi_pdisposition"
CLASSES = {"FALSE POSITIVE": 0, "CANDIDATE": 1}
MAX_MISSING = 0.5
MAX_CORR = 0.9

LEAKY = {
    "koi_score": "Robovetter confidence score",
    "koi_fpflag_nt": "vetting flag",
    "koi_fpflag_ss": "vetting flag",
    "koi_fpflag_co": "vetting flag",
    "koi_fpflag_ec": "vetting flag",
    "koi_disposition": "another disposition label",
    "kepler_name": "planet naming information",
    "koi_comment": "disposition explanation",
    "koi_count": "planet-candidate count for the system",
}
BOOKKEEPING = {
    "rowid", "kepid", "kepoi_name", "koi_tce_plnt_num", "koi_tce_delivname",
    "koi_vet_stat", "koi_vet_date", "koi_disp_prov", "koi_parm_prov",
}


def load_data(raw_data):
    """Keep rows with one of the two target classes."""
    if TARGET not in raw_data:
        raise ValueError(f"Required target column '{TARGET}' is missing.")

    data = raw_data.loc[raw_data[TARGET].isin(CLASSES)].reset_index(drop=True)
    if data.empty:
        raise ValueError(f"No rows have a usable '{TARGET}' label.")
    return data


def screen_columns(data):
    """Select numeric, sufficiently complete, non-constant, non-redundant features."""
    verdict = {}
    candidates = []

    for column in data.columns:
        if column == TARGET:
            verdict[column] = ("target", "label to predict")
        elif column in LEAKY:
            verdict[column] = ("drop", f"target leakage: {LEAKY[column]}")
        elif column in BOOKKEEPING:
            verdict[column] = ("drop", "identifier or bookkeeping")
        elif data[column].isna().mean() > MAX_MISSING:
            verdict[column] = ("drop", f"more than {MAX_MISSING:.0%} missing")
        elif data[column].nunique() <= 1:
            verdict[column] = ("drop", "constant")
        elif not pd.api.types.is_numeric_dtype(data[column]):
            verdict[column] = ("drop", "non-numeric")
        else:
            candidates.append(column)

    correlation = data[candidates].corr(method="spearman").abs()
    kept = []
    for column in candidates:
        duplicate = next(
            (existing for existing in kept if correlation.loc[column, existing] > MAX_CORR),
            None,
        )
        if duplicate is None:
            kept.append(column)
            verdict[column] = ("keep", "measurement")
        else:
            verdict[column] = ("drop", f"highly correlated with {duplicate}")

    result = pd.DataFrame.from_dict(
        verdict, orient="index", columns=["decision", "reason"]
    )
    result.index.name = "column"
    return result, kept
