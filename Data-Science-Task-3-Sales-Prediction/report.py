"""
report.py
=========
Builds RESULTS.md and the downloadable PDF project report. Every number is
read from the files produced by ``train.py`` - nothing is typed in by hand.
"""

from __future__ import annotations

import io

import pandas as pd

from eda import compute_insights
from utils import (CLEAN_CSV, CLEANING_REPORT_JSON, COMPARISON_CSV, EDA_DIR,
                   FEATURES, METADATA_JSON, PDF_REPORT_PATH, RESULTS_MD,
                   SOURCE_JSON, TARGET, UNIT_NOTE, load_json, ensure_dirs)

CAUTION = ("Predictions come from a model trained on a single, small (200-row) "
           "public data set. They describe patterns in that data only and must "
           "not be treated as guaranteed real-world sales forecasts.")


def _md_table(df: pd.DataFrame, floats: int = 4) -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table."""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = []
    for _, row in df.iterrows():
        cells = [f"{v:.{floats}f}" if isinstance(v, float) else str(v)
                 for v in row]
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep] + body)


def _load():
    return (load_json(SOURCE_JSON), load_json(CLEANING_REPORT_JSON),
            load_json(METADATA_JSON), pd.read_csv(COMPARISON_CSV),
            pd.read_csv(CLEAN_CSV))


def _summary_sentences(meta: dict, results: pd.DataFrame, ins: dict) -> list[str]:
    best = results[results["Best"]].iloc[0]
    strongest = ins["strongest_channel"]
    return [
        (f"Best model on the held-out test set: {best['Model']} "
         f"(RMSE {best['RMSE']:.4f}, MAE {best['MAE']:.4f}, "
         f"R2 {best['R2']:.4f})."),
        (f"Strongest correlation with Sales: {strongest} "
         f"(r = {ins['correlation_with_sales'][strongest]:.3f})."),
        (f"The test set contains only {meta['test_rows']} rows, so metric "
         f"differences between close models are not strongly conclusive."),
    ]


def write_results_md() -> str:
    """Write RESULTS.md from the saved artifacts and return its text."""
    source, cleaning, meta, results, df = _load()
    ins = compute_insights(df)
    cols = ["Rank", "Model", "MAE", "MSE", "RMSE", "R2", "CV_RMSE_train", "Train_R2"]
    after = cleaning["after"]
    text = f"""# Results

> Generated automatically by `train.py` on {meta['trained_at']} (scikit-learn {meta['sklearn_version']}, Python {meta['python_version']}).
> All numbers below were produced by actually training the models on the downloaded data set.

## Data
- Source: {source['source_url']}
- Rows after cleaning: {after['rows']} (removed: {cleaning['rows_removed_total']})
- Train / test split: {meta['train_rows']} / {meta['test_rows']} rows (test size {meta['test_size']}, random_state {meta['random_state']})

## Model comparison (held-out test set)

{_md_table(results[cols])}

*MAE/MSE/RMSE: lower is better. R2: higher is better. `CV_RMSE_train` is the 5-fold cross-validated RMSE on the training split only. `Train_R2` is shown to reveal over-fitting.*

**Best model: {meta['best_model']}** - selected by {meta['selection_criterion']}
Selected hyper-parameters: `{meta['best_model_params']}`

## Key findings
""" + "\n".join(f"- {s}" for s in _summary_sentences(meta, results, ins)) + f"""

| Channel | Correlation with Sales | Standardised regression coefficient |
| --- | --- | --- |
""" + "\n".join(
        f"| {f} | {ins['correlation_with_sales'][f]:.3f} | {ins['standardized_coefficients'][f]:.3f} |"
        for f in FEATURES) + f"""

- Linear model with a TV x Radio interaction term: 5-fold CV R2 = {ins['cv_r2_with_tv_radio_interaction']:.4f} vs {ins['cv_r2_additive']:.4f} without it (descriptive check on the full data).

## Units
{UNIT_NOTE}

## Caution
{CAUTION}
Correlation does not imply causation.
"""
    RESULTS_MD.write_text(text, encoding="utf-8")
    return text


def build_pdf_report() -> bytes:
    """Build the project report PDF in memory and return its bytes."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (Image, PageBreak, Paragraph,
                                    SimpleDocTemplate, Spacer, Table,
                                    TableStyle)

    source, cleaning, meta, results, df = _load()
    ins = compute_insights(df)
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], textColor=colors.HexColor("#6C5CE7"))
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=colors.HexColor("#2D3436"))
    body = ParagraphStyle("body", parent=styles["BodyText"], leading=15)
    small = ParagraphStyle("small", parent=body, fontSize=8, textColor=colors.grey)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm,
                            title="Sales Prediction Using Machine Learning",
                            author="Ankita Gupta")
    story = [
        Paragraph("Sales Prediction Using Machine Learning", styles["Title"]),
        Paragraph("An Interactive Data Analytics and Predictive Modeling System "
                  "for Advertising-Based Sales Forecasting", styles["Heading3"]),
        Paragraph("Author: Ankita Gupta | OASIS INFOBYTE Data Science Internship | "
                  f"Generated: {meta['trained_at']}", body),
        Spacer(1, 12),
        Paragraph("1. Dataset", h1),
        Paragraph(f"Source: {source['source_url']}<br/>Rows: {source['rows']} | "
                  f"Columns: TV, Radio, Newspaper (advertising budgets) and Sales (target).<br/>"
                  f"SHA-256 of the downloaded file: {source['sha256'][:32]}...", body),
        Paragraph(UNIT_NOTE, body),
        Paragraph("2. Data cleaning", h1),
        Paragraph(f"Rows before: {cleaning['before']['rows']}; after: "
                  f"{cleaning['after']['rows']}. Missing values: "
                  f"{sum(cleaning['before']['missing_values'].values())}; duplicate rows: "
                  f"{cleaning['before']['duplicate_rows']}. Outliers were detected with the "
                  "1.5 x IQR rule and kept (plausible values).", body),
        Paragraph("3. Model comparison (test set)", h1),
        Paragraph(f"Train/test split: {meta['train_rows']}/{meta['test_rows']} rows, "
                  f"random_state {meta['random_state']}. Best model is chosen by lowest RMSE.", body),
    ]
    data = [["Rank", "Model", "MAE", "MSE", "RMSE", "R2"]]
    for _, r in results.iterrows():
        data.append([int(r["Rank"]), r["Model"], f"{r['MAE']:.4f}", f"{r['MSE']:.4f}",
                     f"{r['RMSE']:.4f}", f"{r['R2']:.4f}"])
    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#6C5CE7")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#E8FFF6")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    story += [table, Spacer(1, 8),
              Paragraph(f"<b>Best model: {meta['best_model']}</b> "
                        f"(parameters: {meta['best_model_params']}).", body)]

    def add_image(name: str, caption: str, width_cm: float = 15.0):
        path = EDA_DIR / name
        if path.exists():
            from reportlab.lib.utils import ImageReader
            w, h = ImageReader(str(path)).getSize()
            width = width_cm * cm
            story.extend([Spacer(1, 6), Image(str(path), width=width,
                                              height=width * h / w),
                          Paragraph(caption, small)])

    add_image("11_model_comparison.png", "Figure 1: Model comparison on the test set.")
    story.append(PageBreak())
    story.append(Paragraph("4. Exploratory analysis", h1))
    add_image("06_correlation_heatmap.png", "Figure 2: Correlation heatmap.", 9)
    add_image("08_feature_relationships.png", "Figure 3: Advertising channel vs Sales.")
    add_image("09_actual_vs_predicted_best_model.png",
              "Figure 4: Actual vs predicted sales (best model).", 9)
    story.append(PageBreak())
    story.append(Paragraph("5. Business insights (data-derived)", h1))
    for f in FEATURES:
        story.append(Paragraph(
            f"<b>{f}</b>: correlation with Sales r = {ins['correlation_with_sales'][f]:.3f}; "
            f"standardised regression coefficient = {ins['standardized_coefficients'][f]:.3f}.",
            body))
    story += [Paragraph(f"Strongest relationship: <b>{ins['strongest_channel']}</b>. "
                        "Correlation does not necessarily imply causation.", body),
              Paragraph("6. Limitations", h1), Paragraph(CAUTION, body)]
    doc.build(story)
    return buf.getvalue()


def write_pdf_report() -> str:
    """Build the PDF and save it to ``reports/``."""
    ensure_dirs()
    PDF_REPORT_PATH.write_bytes(build_pdf_report())
    return str(PDF_REPORT_PATH)
