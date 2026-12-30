"""Fetch and cache the NASA Kepler Objects of Interest dataset."""

import os
import tempfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

DATASET_PATH = Path(__file__).resolve().parent / "raw_dataset" / "koi_dataset.csv"
NASA_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
QUERY = urlencode({"query": "SELECT * FROM cumulative", "format": "csv"})


def fetch_dataset():
    """Return the local dataset, downloading it only if it is missing."""
    if DATASET_PATH.is_file() and DATASET_PATH.stat().st_size > 0:
        return DATASET_PATH

    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None

    try:
        with urlopen(f"{NASA_URL}?{QUERY}", timeout=120) as response:
            data = response.read()

        if not data or b"kepoi_name" not in data.splitlines()[0]:
            raise ValueError("NASA returned an invalid or empty KOI dataset.")

        with tempfile.NamedTemporaryFile(
            dir=DATASET_PATH.parent, delete=False
        ) as temporary_file:
            temporary_file.write(data)
            temporary_path = Path(temporary_file.name)

        os.replace(temporary_path, DATASET_PATH)
        return DATASET_PATH
    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()


if __name__ == "__main__":
    print(fetch_dataset())
