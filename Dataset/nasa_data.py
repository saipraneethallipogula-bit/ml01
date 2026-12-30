"""Fetch the Kepler Q1-Q17 DR25 KOI table from the NASA Exoplanet Archive.

No raw dataset is stored in this repository. Data is retrieved on demand through
the Archive's public TAP synchronous-query endpoint.
"""
from io import StringIO

import pandas as pd
import requests

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
TAP_QUERY = "select * from q1_q17_dr25_koi"
REQUIRED_COLUMNS = {"koi_pdisposition"}


def fetch_koi_data(timeout=120):
    """Return the complete DR25 KOI table as a DataFrame.

    Raises RuntimeError with an actionable message if NASA is unavailable or
    returns an invalid/empty response. Nothing is written to disk.
    """
    try:
        response = requests.get(
            TAP_URL,
            params={"query": TAP_QUERY, "format": "csv"},
            headers={"User-Agent": "ml01-exoplanet-classification/1.0"},
            timeout=timeout,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Could not retrieve the Kepler DR25 dataset from NASA Exoplanet "
            f"Archive ({TAP_URL}): {exc}"
        ) from exc

    body = response.text.strip()
    if not body:
        raise RuntimeError("NASA Exoplanet Archive returned an empty response.")

    try:
        data = pd.read_csv(StringIO(body), low_memory=False)
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        preview = body[:300].replace("\n", " ")
        raise RuntimeError(
            "NASA Exoplanet Archive did not return a valid CSV response. "
            f"Response preview: {preview}"
        ) from exc

    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        preview = body[:300].replace("\n", " ")
        raise RuntimeError(
            "NASA response is missing required column(s): "
            f"{', '.join(sorted(missing))}. Response preview: {preview}"
        )
    if data.empty:
        raise RuntimeError("NASA Exoplanet Archive returned zero KOI records.")

    print(
        "Fetched Kepler Q1-Q17 DR25 KOI dataset from NASA Exoplanet Archive: "
        f"{len(data):,} rows, {len(data.columns):,} columns."
    )
    return data
