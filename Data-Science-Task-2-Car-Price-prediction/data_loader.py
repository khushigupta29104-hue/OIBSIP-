"""
data_loader.py
--------------
Automatic, credential-free dataset download with validation and fallbacks.

DATASET
    CarDekho Used Car Data (Kaggle: "manishkr1754/cardekho-used-car-data"),
    ~15,400 used-car listings scraped from CarDekho.com (India).
    The CSV is mirrored in the public GitHub repository
    `manishkr1754/CarDekho_Used_Car_Price_Prediction`, which lets us download it
    directly - no Kaggle login, API token or manual download needed.

FALLBACK STRATEGY (tried in order, the source actually used is always recorded
in dataset/dataset_source.json and logged - nothing is switched silently):
    1. Primary  : GitHub raw URL.
    2. Fallback : jsDelivr CDN mirror of the *same* GitHub file.
    3. Last resort: a valid copy of the same CSV already placed at
                    dataset/car_data.csv (it is validated before use).
    If none of these works a clear DatasetDownloadError is raised.
    No fake or synthetic records are ever created.

Run on its own:   python data_loader.py          (add --force to re-download)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests

from utils import (
    DATASET_DIR,
    DATASET_INFO_PATH,
    RAW_DATA_PATH,
    ensure_directories,
    load_json,
    save_json,
    setup_logging,
)

logger = logging.getLogger(__name__)

DATASET_NAME = "CarDekho Used Car Data"
DATASET_ORIGIN = {
    "name": DATASET_NAME,
    "author": "Manish Kumar (Kaggle user: manishkr1754)",
    "original_data_owner": "CarDekho.com (listings collected from the website)",
    "kaggle_page": "https://www.kaggle.com/datasets/manishkr1754/cardekho-used-car-data",
    "github_mirror": "https://github.com/manishkr1754/CarDekho_Used_Car_Price_Prediction",
    "currency": "INR (Indian Rupees)",
    "note": (
        "Please check the Kaggle page for the licence/terms of use before "
        "redistributing the data. This project uses it for educational purposes."
    ),
}

DATASET_SOURCES: list[dict[str, str]] = [
    {
        "name": "GitHub raw (primary)",
        "url": "https://raw.githubusercontent.com/manishkr1754/CarDekho_Used_Car_Price_Prediction/main/notebooks/data/cardekho_dataset.csv",
    },
    {
        "name": "jsDelivr CDN mirror of the same GitHub file (fallback)",
        "url": "https://cdn.jsdelivr.net/gh/manishkr1754/CarDekho_Used_Car_Price_Prediction@main/notebooks/data/cardekho_dataset.csv",
    },
]

# Columns the rest of the project relies on (an index column "Unnamed: 0" is also present).
REQUIRED_COLUMNS = [
    "car_name", "brand", "model", "vehicle_age", "km_driven", "seller_type",
    "fuel_type", "transmission_type", "mileage", "engine", "max_power",
    "seats", "selling_price",
]
MIN_EXPECTED_ROWS = 10_000


class DatasetDownloadError(RuntimeError):
    """Raised when the dataset cannot be downloaded or validated."""


# --------------------------------------------------------------------------- #
def validate_dataset(df: pd.DataFrame) -> None:
    """Raise ValueError if `df` does not look like the expected CarDekho file."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing expected columns: {missing}")
    if len(df) < MIN_EXPECTED_ROWS:
        raise ValueError(f"only {len(df)} rows found (expected at least {MIN_EXPECTED_ROWS})")
    if not pd.api.types.is_numeric_dtype(df["selling_price"]):
        raise ValueError("'selling_price' is not numeric")


def _download_one(source: dict[str, str], timeout: int, retries: int) -> bytes:
    """Download one URL (with a few retries) and return the raw bytes."""
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            logger.info("Downloading from %s (attempt %d/%d)...", source["name"], attempt, retries)
            response = requests.get(
                source["url"], timeout=timeout, headers={"User-Agent": "Mozilla/5.0 (Car-Price-Prediction project)"}
            )
            response.raise_for_status()
            if not response.content:
                raise ValueError("empty response")
            return response.content
        except Exception as exc:  # network errors, HTTP errors, ...
            last_error = exc
            logger.warning("  failed: %s", exc)
            time.sleep(1.5 * attempt)
    raise DatasetDownloadError(f"{source['name']}: {last_error}")


def _write_atomic(content: bytes) -> None:
    """Write the file via a temporary name so a failed download never leaves a broken CSV."""
    tmp_path = RAW_DATA_PATH.with_suffix(".tmp")
    tmp_path.write_bytes(content)
    os.replace(tmp_path, RAW_DATA_PATH)


def download_dataset(force: bool = False, timeout: int = 60, retries: int = 2) -> dict[str, Any]:
    """
    Make sure `dataset/car_data.csv` exists and is valid; download it if necessary.

    Returns a dictionary describing the dataset source (also saved as JSON).
    """
    ensure_directories()

    # 1) Re-use an existing valid local file unless a fresh download is forced.
    if RAW_DATA_PATH.exists() and not force:
        try:
            existing = pd.read_csv(RAW_DATA_PATH)
            validate_dataset(existing)
            info = load_json(DATASET_INFO_PATH) or {
                "source_used": "Existing local file (origin not recorded)",
                "rows": len(existing),
                "columns": existing.shape[1],
            }
            logger.info("Dataset already available locally: %s (%d rows)", RAW_DATA_PATH, len(existing))
            return info
        except Exception as exc:
            logger.warning("Local dataset is not usable (%s) - downloading a fresh copy.", exc)

    # 2) Try every download source in order.
    errors: list[str] = []
    for source in DATASET_SOURCES:
        try:
            content = _download_one(source, timeout=timeout, retries=retries)
            df = pd.read_csv(io.BytesIO(content))
            validate_dataset(df)
        except Exception as exc:
            errors.append(f"{source['name']}: {exc}")
            logger.error("Source rejected -> %s", exc)
            continue

        _write_atomic(content)
        info = {
            **DATASET_ORIGIN,
            "source_used": source["name"],
            "url_used": source["url"],
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sha256": hashlib.sha256(content).hexdigest(),
            "file_size_bytes": len(content),
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "is_fallback_source": source is not DATASET_SOURCES[0],
        }
        save_json(info, DATASET_INFO_PATH)
        if info["is_fallback_source"]:
            logger.warning("Primary source failed; the FALLBACK source was used (recorded in %s).", DATASET_INFO_PATH.name)
        logger.info("Dataset saved to %s (%d rows, %d columns).", RAW_DATA_PATH, len(df), df.shape[1])
        return info

    raise DatasetDownloadError(
        "Could not download a valid dataset from any source:\n  - "
        + "\n  - ".join(errors)
        + "\n\nWhat you can do:\n"
        "  1. Check your internet connection / proxy / firewall and run:  python data_loader.py --force\n"
        f"  2. Open the primary URL in a browser and save the file as: {RAW_DATA_PATH}\n"
        f"     {DATASET_SOURCES[0]['url']}\n"
        "     (the file is validated before it is used)."
    )


def load_raw_dataset() -> pd.DataFrame:
    """Load the raw dataset, downloading it first if it is not available."""
    if not RAW_DATA_PATH.exists():
        download_dataset()
    try:
        return pd.read_csv(RAW_DATA_PATH)
    except Exception as exc:
        raise DatasetDownloadError(
            f"Could not read {RAW_DATA_PATH}: {exc}. Delete it and run `python data_loader.py --force`."
        ) from exc


def get_dataset_info() -> dict[str, Any]:
    """Return the saved dataset source information (or the static origin if none is saved)."""
    return load_json(DATASET_INFO_PATH) or dict(DATASET_ORIGIN)


# --------------------------------------------------------------------------- #
def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Download the CarDekho used-car dataset.")
    parser.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = parser.parse_args()
    try:
        info = download_dataset(force=args.force)
    except DatasetDownloadError as exc:
        logger.error("%s", exc)
        raise SystemExit(1)
    print("\nDataset ready:")
    for key in ("source_used", "rows", "columns", "downloaded_at_utc"):
        if key in info:
            print(f"  {key}: {info[key]}")
    print(f"  saved at: {DATASET_DIR / RAW_DATA_PATH.name}")


if __name__ == "__main__":
    main()
