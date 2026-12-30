"""Download and cache the complete Kepler Objects of Interest (KOI) dataset.

The dataset is downloaded from the NASA Exoplanet Archive's TAP service and
stored at python/dataset/raw_dataset/koi_dataset.csv.
"""

from __future__ import annotations

import csv
import logging
import os
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


LOGGER = logging.getLogger(__name__)

NASA_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
KOI_QUERY = "SELECT * FROM cumulative"
REQUEST_TIMEOUT_SECONDS = 120
CHUNK_SIZE_BYTES = 1024 * 1024

# Resolve paths from this file, not the caller's current working directory.
DATASET_DIR = Path(__file__).resolve().parent / "raw_dataset"
DATASET_PATH = DATASET_DIR / "koi_dataset.csv"


def _is_dataset_available(dataset_path: Path = DATASET_PATH) -> bool:
    """Return True when a non-empty dataset file is already present."""
    return dataset_path.is_file() and dataset_path.stat().st_size > 0


def fetch_dataset(dataset_path: Path = DATASET_PATH) -> Path:
    """Return the cached KOI dataset, downloading it only when necessary.

    The download is written to a temporary file and moved into place only
    after the response has been validated. A failed or interrupted download
    therefore cannot leave a partial dataset at the final path.
    """
    dataset_path = Path(dataset_path)

    if _is_dataset_available(dataset_path):
        LOGGER.info("KOI dataset already exists: %s", dataset_path)
        return dataset_path

    dataset_path.parent.mkdir(parents=True, exist_ok=True)

    query_parameters = urlencode(
        {
            "query": KOI_QUERY,
            "format": "csv",
        }
    )
    request = Request(
        f"{NASA_TAP_URL}?{query_parameters}",
        headers={"User-Agent": "ml01-koi-dataset-fetcher/1.0"},
    )

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dataset_path.parent,
            prefix=f".{dataset_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                while chunk := response.read(CHUNK_SIZE_BYTES):
                    temporary_file.write(chunk)

        # Reject API error pages or malformed/empty responses before caching.
        with temporary_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file)
            header = next(reader, None)
            first_data_row = next(reader, None)

        if not header or not first_data_row:
            raise ValueError("NASA returned an empty KOI dataset.")

        normalized_header = {column.strip().lower() for column in header}
        required_columns = {"kepoi_name", "koi_disposition"}
        if not required_columns.issubset(normalized_header):
            raise ValueError(
                "NASA response is not the expected KOI cumulative table. "
                f"Received columns: {header[:10]}"
            )

        os.replace(temporary_path, dataset_path)
        temporary_path = None

        LOGGER.info("Downloaded KOI dataset to %s", dataset_path)
        return dataset_path

    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
        raise RuntimeError(f"Could not fetch the NASA KOI dataset: {error}") from error

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    saved_path = fetch_dataset()
    print(f"KOI dataset available at: {saved_path}")
