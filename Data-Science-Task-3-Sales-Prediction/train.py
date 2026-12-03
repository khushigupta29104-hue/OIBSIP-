"""
train.py
========
Runs the COMPLETE pipeline end to end:

1. download the real Advertising data set
2. inspect + clean it, validate it
3. split into train/test (one reproducible split)
4. train and evaluate the four models, select the best one
5. save models, tables, metadata
6. create EDA / result figures
7. write RESULTS.md and the PDF report

Usage (from the project root):  python train.py
"""

from __future__ import annotations

import time

from data_loader import download_dataset, load_raw_dataframe
from eda import save_interactive_plots, save_static_plots
from model import (compute_feature_importance, save_artifacts,
                   train_and_evaluate)
from preprocessing import (clean_dataset, inspect_dataframe, split_data,
                           validate_dataframe)
from report import write_pdf_report, write_results_md
from utils import ensure_dirs, setup_console


def run_pipeline(force_download: bool = False, verbose: bool = True) -> dict:
    """Execute every step and return a short summary dictionary."""
    start = time.time()
    ensure_dirs()
    say = print if verbose else (lambda *a, **k: None)

    say("=" * 60)
    say("SALES PREDICTION - TRAINING PIPELINE")
    say("=" * 60)

    say("\n[1/7] Downloading data set ...")
    source = download_dataset(force=force_download, verbose=verbose)

    say("\n[2/7] Inspecting and cleaning data ...")
    raw = load_raw_dataframe()
    info = inspect_dataframe(raw)
    say(f"[data] Raw shape: {info['rows']} rows x {info['columns']} columns")
    say(f"[data] Missing values: {sum(info['missing_values'].values())} | "
        f"Duplicate rows: {info['duplicate_rows']}")
    clean, report = clean_dataset(raw, save=True)
    validate_dataframe(clean)
    say(f"[data] Cleaned shape: {clean.shape[0]} rows (removed "
        f"{report['rows_removed_total']}); validation passed")
    for col, det in report["steps"][-1]["details"].items():
        if det["outlier_count"]:
            say(f"[data] Outliers kept in {col}: {det['outlier_values']}")

    say("\n[3/7] Splitting data (train/test, reproducible) ...")
    X_train, X_test, y_train, y_test = split_data(clean)
    split_info = {"train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
                  "test_size": float(len(X_test) / len(clean))}
    say(f"[split] train={len(X_train)}  test={len(X_test)}")

    say("\n[4/7] Training and evaluating four models ...")
    models, results, predictions, best = train_and_evaluate(
        X_train, X_test, y_train, y_test, verbose=verbose)

    say("\n[5/7] Saving models and result tables ...")
    importance = compute_feature_importance(models, X_test, y_test)
    meta = save_artifacts(models, results, predictions, importance, best,
                          clean, split_info)
    say(f"[save] Best model: {best}")

    say("\n[6/7] Creating EDA and result figures ...")
    pngs = save_static_plots(clean, results, predictions, importance, best)
    htmls = save_interactive_plots(clean, results, predictions, importance, best)
    say(f"[eda] {len(pngs)} PNG + {len(htmls)} interactive HTML figures saved")

    say("\n[7/7] Writing RESULTS.md and PDF report ...")
    write_results_md()
    write_pdf_report()

    best_row = results[results["Best"]].iloc[0]
    say("\n" + "=" * 60)
    say("MODEL COMPARISON (test set)")
    say(results[["Rank", "Model", "MAE", "MSE", "RMSE", "R2"]]
        .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    say(f"\nBest model: {best}  (RMSE={best_row['RMSE']:.4f}, "
        f"R2={best_row['R2']:.4f})")
    say(f"Finished in {time.time() - start:.1f} seconds.")
    say("=" * 60)
    return {"best_model": best, "metrics": best_row.to_dict(), "source": source,
            "metadata": meta}


if __name__ == "__main__":
    setup_console()
    try:
        run_pipeline(force_download=True)
    except Exception as exc:  # show a clean message instead of a long trace
        print(f"\nERROR: {exc}")
        raise SystemExit(1)
