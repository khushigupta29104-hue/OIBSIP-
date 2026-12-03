"""
data_loader.py
==============
Automatic download of the genuine public *Advertising* data set and loading
of the raw file into a pandas DataFrame.

The data set (200 markets; TV, Radio, Newspaper advertising budgets and Sales)
is the one distributed with the book "An Introduction to Statistical Learning"
(James, Witten, Hastie, Tibshirani). No login, API key or Kaggle account is
needed: the CSV is fetched from public GitHub mirrors.
"""

from __future__ import annotations

import hashlib
import io
import urllib.error
import urllib.request

import pandas as pd

from utils import (FEATURES, RAW_CSV, SOURCE_JSON, TARGET, UNIT_NOTE,
                   ensure_dirs, load_json, now_iso, save_json)

# Public mirrors of the same data set, tried in order.
SOURCES = [
    {
        "name": "ISLR Advertising.csv (GitHub: nguyen-toan/ISLR)",
        "url": "https://raw.githubusercontent.com/nguyen-toan/ISLR/master/dataset/Advertising.csv",
    },
    {
        "name": "ISLR Advertising.csv (GitHub: JWarmenhoven/ISLR-python)",
        "url": "https://raw.githubusercontent.com/JWarmenhoven/ISLR-python/master/Notebooks/Data/Advertising.csv",
    },
    {
        "name": "Advertising.csv (GitHub: justmarkham/scikit-learn-videos)",
        "url": "https://raw.githubusercontent.com/justmarkham/scikit-learn-videos/master/data/Advertising.csv",
    },
    {
        "name": "Advertising.csv (GitHub: selva86/datasets)",
        "url": "https://raw.githubusercontent.com/selva86/datasets/master/Advertising.csv",
    },
]

MIN_EXPECTED_ROWS = 100
TIMEOUT_SECONDS = 30


class DatasetDownloadError(RuntimeError):
    """Raised when the data set cannot be downloaded from any source."""


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the unnamed index column and standardise column names.

    Different mirrors use different capitalisation (``radio`` / ``Radio``)
    and some include an unnamed row-number column. This returns a frame with
    exactly the columns TV, Radio, Newspaper, Sales.
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    drop = [c for c in df.columns if c == "" or c.lower().startswith("unnamed")]
    df = df.drop(columns=drop)
    wanted = {c.lower(): c for c in FEATURES + [TARGET]}
    df = df.rename(columns={c: wanted[c.lower()] for c in df.columns
                            if c.lower() in wanted})
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Downloaded file is missing columns: {missing}")
    return df[FEATURES + [TARGET]]


def _validate_bytes(content: bytes) -> pd.DataFrame:
    """Parse downloaded bytes and make sure they look like the right data."""
    df = pd.read_csv(io.BytesIO(content))
    df = normalize_columns(df)
    if len(df) < MIN_EXPECTED_ROWS:
        raise ValueError(f"Only {len(df)} rows found; expected at least "
                         f"{MIN_EXPECTED_ROWS}.")
    return df


def _fetch(url: str) -> bytes:
    """Download ``url`` and return its bytes."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return response.read()


def download_dataset(force: bool = False, verbose: bool = True) -> dict:
    """Download the Advertising data set to ``dataset/advertising.csv``.

    The original bytes are saved untouched. A ``dataset_source.json`` file
    documents where the data came from.

    Parameters
    ----------
    force : bool
        Re-download even if a valid local copy already exists.
    verbose : bool
        Print progress messages.

    Returns
    -------
    dict
        The contents of ``dataset_source.json``.
    """
    ensure_dirs()

    if not force and RAW_CSV.exists() and SOURCE_JSON.exists():
        try:
            _validate_bytes(RAW_CSV.read_bytes())
            if verbose:
                print(f"[data] Using existing dataset: {RAW_CSV.name}")
            return load_json(SOURCE_JSON)
        except Exception as exc:
            if verbose:
                print(f"[data] Existing file unusable ({exc}); re-downloading.")

    errors: list[str] = []
    for source in SOURCES:
        url = source["url"]
        if verbose:
            print(f"[data] Downloading from {url}")
        try:
            content = _fetch(url)
            df = _validate_bytes(content)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError,
                pd.errors.ParserError) as exc:
            errors.append(f"{url} -> {exc}")
            if verbose:
                print(f"[data]   failed: {exc}")
            continue

        RAW_CSV.write_bytes(content)
        info = {
            "dataset_name": "Advertising (TV, Radio, Newspaper vs Sales)",
            "source_name": source["name"],
            "source_url": url,
            "alternative_mirror_urls": [s["url"] for s in SOURCES if s["url"] != url],
            "original_reference": ("James, G., Witten, D., Hastie, T., Tibshirani, R. "
                                   "'An Introduction to Statistical Learning'. "
                                   "Data set 'Advertising'. https://www.statlearning.com"),
            "downloaded_at": now_iso(),
            "saved_as": "dataset/advertising.csv",
            "sha256": hashlib.sha256(content).hexdigest(),
            "file_size_bytes": len(content),
            "rows": int(len(df)),
            "columns_in_original_file": list(pd.read_csv(io.BytesIO(content)).columns),
            "columns_used": list(df.columns),
            "synthetic_data": False,
            "units_note": UNIT_NOTE,
            "licence_note": ("The data accompanies a published textbook and is "
                             "mirrored publicly on GitHub. Check the original "
                             "source for terms of reuse."),
        }
        save_json(info, SOURCE_JSON)
        if verbose:
            print(f"[data] Saved {len(df)} rows to {RAW_CSV}")
        return info

    # All remote sources failed: fall back to a valid local copy if present.
    if RAW_CSV.exists():
        try:
            _validate_bytes(RAW_CSV.read_bytes())
            if verbose:
                print("[data] Download failed; using the existing local copy.")
            if SOURCE_JSON.exists():
                return load_json(SOURCE_JSON)
        except Exception:
            pass

    raise DatasetDownloadError(
        "Could not download the Advertising data set. Check your internet "
        "connection and try again.\nAttempts:\n  " + "\n  ".join(errors))


def load_raw_dataframe() -> pd.DataFrame:
    """Load ``dataset/advertising.csv`` (normalised column names)."""
    if not RAW_CSV.exists():
        raise FileNotFoundError(
            f"{RAW_CSV} not found. Run `python train.py` to download it.")
    try:
        return normalize_columns(pd.read_csv(RAW_CSV))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        raise ValueError(f"Could not read {RAW_CSV}: {exc}") from exc


if __name__ == "__main__":
    from utils import setup_console

    setup_console()
    meta = download_dataset(force=True)
    print(load_raw_dataframe().head())
    print("Source:", meta["source_url"])
