"""
app.py - Interactive Streamlit dashboard
========================================
Car Price Prediction Using Machine Learning
An Interactive Machine Learning-Based Used Car Price Estimation System

Run with:   streamlit run app.py

The dashboard only shows numbers that come from the real dataset and the real
trained models (dataset/*.csv, models/*.pkl). If those files do not exist yet, the
app offers to download the data and train the models for you.
"""
from __future__ import annotations

import html
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

import eda
from data_loader import get_dataset_info
from model import effect_curve, load_best_model, load_comparison, predict_price
from preprocessing import (
    FEATURE_LABELS,
    FEATURES,
    TARGET,
    build_model_defaults,
)
from utils import (
    BEST_MODEL_PATH,
    CLEAN_DATA_PATH,
    CLEANING_REPORT_PATH,
    COMPARISON_PATH,
    PALETTE,
    format_inr,
    format_inr_full,
    indian_grouping,
    load_json,
)

PRICE = eda.PRICE  # price in lakh rupees (for charts)

# --------------------------------------------------------------------------- #
# Page setup and styling
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Car Price Prediction", page_icon="🚗", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', 'Segoe UI', Arial, sans-serif; }
h1, h2, h3, h4 { font-family: 'Poppins', 'Segoe UI', Arial, sans-serif !important; color: #1E1B4B; }
.stApp { background: #F5F7FF; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }
[data-testid="stSidebar"] { background: linear-gradient(185deg, #1E1B4B 0%, #312E81 60%, #4338CA 100%); }
[data-testid="stSidebar"] * { color: #E0E7FF; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.18); }
.side-brand { font-family: 'Poppins', sans-serif; font-weight: 700; font-size: 1.25rem; color: #FFFFFF !important; line-height: 1.2; }
.side-sub { font-size: 0.78rem; opacity: 0.8; margin-bottom: 0.4rem; }
.side-stat { background: rgba(255,255,255,0.10); border-radius: 12px; padding: 10px 12px; margin-top: 8px; font-size: 0.82rem; }
.side-stat b { color: #FFFFFF; }
.hero { background: linear-gradient(120deg, #4F46E5 0%, #7C3AED 50%, #06B6D4 100%); color: white; border-radius: 22px;
        padding: 30px 36px; margin-bottom: 22px; box-shadow: 0 12px 30px rgba(79,70,229,0.28); }
.hero h1 { color: white !important; font-size: 2.0rem; margin: 0 0 4px 0; }
.hero p { margin: 0; opacity: 0.93; font-size: 1.02rem; }
.hero .tag { display: inline-block; background: rgba(255,255,255,0.18); border-radius: 999px; padding: 3px 12px;
             font-size: 0.78rem; margin-bottom: 10px; }
.metric-card { background: white; border-radius: 16px; padding: 16px 18px; box-shadow: 0 4px 16px rgba(30,27,75,0.08); height: 100%; }
.mc-icon { font-size: 1.35rem; }
.mc-label { color: #64748B; font-size: 0.80rem; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; margin-top: 2px; }
.mc-value { font-family: 'Poppins', sans-serif; color: #1E1B4B; font-size: 1.55rem; font-weight: 700; margin: 2px 0; }
.mc-sub { color: #64748B; font-size: 0.80rem; }
.info-card { background: white; border-radius: 16px; padding: 18px 22px; margin-bottom: 16px; box-shadow: 0 4px 16px rgba(30,27,75,0.07);
             border-left: 5px solid #4F46E5; }
.ic-title { font-family: 'Poppins', sans-serif; font-weight: 600; color: #1E1B4B; font-size: 1.05rem; margin-bottom: 6px; }
.ic-body { color: #334155; font-size: 0.94rem; line-height: 1.6; }
.ic-body ul, .ic-body ol { margin: 4px 0 0 0; padding-left: 20px; }
.ic-body li { margin-bottom: 3px; }
.section-title { font-family: 'Poppins', sans-serif; font-size: 1.35rem; font-weight: 600; color: #1E1B4B; margin: 14px 0 2px 0; }
.section-sub { color: #64748B; margin-bottom: 12px; font-size: 0.93rem; }
.price-card { background: linear-gradient(135deg, #10B981 0%, #06B6D4 100%); color: white; border-radius: 22px; padding: 26px 30px;
              box-shadow: 0 12px 30px rgba(16,185,129,0.30); text-align: center; }
.price-card .pc-label { font-size: 0.95rem; opacity: 0.92; }
.price-card .pc-value { font-family: 'Poppins', sans-serif; font-size: 2.7rem; font-weight: 700; margin: 4px 0; }
.price-card .pc-sub { font-size: 0.95rem; opacity: 0.95; }
.insight { background: white; border-radius: 14px; padding: 14px 16px; box-shadow: 0 3px 12px rgba(30,27,75,0.07); height: 100%; border-top: 4px solid #8B5CF6; }
.insight .it { font-weight: 600; color: #1E1B4B; margin-bottom: 4px; }
.insight .tx { color: #475569; font-size: 0.9rem; line-height: 1.5; }
.chip { display: inline-block; background: #EEF2FF; color: #4338CA; border-radius: 999px; padding: 2px 10px; font-size: 0.78rem; margin: 2px 4px 2px 0; font-weight: 500; }
div[data-testid="stButton"] > button[kind="primary"] { background: linear-gradient(90deg, #4F46E5, #7C3AED); border: 0; border-radius: 12px;
             padding: 0.65rem 1.4rem; font-weight: 600; }
.stTabs [data-baseweb="tab"] { font-weight: 600; }
.footer { text-align: center; color: #94A3B8; font-size: 0.8rem; margin-top: 40px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Small UI helpers
# --------------------------------------------------------------------------- #
def show_chart(fig, key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=key)


def show_table(data, **kwargs) -> None:
    st.dataframe(data, width="stretch", **kwargs)


def metric_card(label: str, value: str, sub: str = "", icon: str = "📊", color: str = PALETTE["primary"]) -> str:
    return (f'<div class="metric-card" style="border-top:4px solid {color}"><div class="mc-icon">{icon}</div>'
            f'<div class="mc-label">{html.escape(label)}</div><div class="mc-value">{html.escape(value)}</div>'
            f'<div class="mc-sub">{html.escape(sub)}</div></div>')


def info_card(title: str, body_html: str, icon: str = "", color: str = PALETTE["primary"]) -> str:
    return (f'<div class="info-card" style="border-left-color:{color}"><div class="ic-title">{icon} {title}</div>'
            f'<div class="ic-body">{body_html}</div></div>')


def section(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="section-title">{title}</div><div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)


def hero(title: str, subtitle: str, tag: str = "") -> None:
    tag_html = f'<span class="tag">{tag}</span><br>' if tag else ""
    st.markdown(f'<div class="hero">{tag_html}<h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def bullets(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def lakh(value: float) -> str:
    return f"₹ {value:,.2f} lakh"


# --------------------------------------------------------------------------- #
# Cached data / model loading (the file modification time is part of the cache key,
# so retraining automatically refreshes the dashboard)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_clean_data(mtime: float) -> pd.DataFrame:
    return pd.read_csv(CLEAN_DATA_PATH)


@st.cache_data(show_spinner=False)
def load_cleaning_report(mtime: float) -> dict:
    return load_json(CLEANING_REPORT_PATH, {})


@st.cache_resource(show_spinner=False)
def get_bundle(mtime: float) -> dict[str, Any]:
    return load_best_model()


@st.cache_resource(show_spinner=False)
def get_comparison(mtime: float) -> dict[str, Any]:
    return load_comparison()


@st.cache_data(show_spinner=False)
def get_model_defaults(mtime: float) -> dict[str, dict[str, Any]]:
    return build_model_defaults(load_clean_data(mtime))


@st.cache_data(show_spinner="Analysing the trained model...")
def compute_effects(_bundle: dict[str, Any], mtime: float) -> dict[str, pd.DataFrame]:
    """Model-estimated average price when one feature is changed for a sample of real cars."""
    df = load_clean_data(mtime)
    X_ref = df.sample(min(len(df), 1200), random_state=7)[FEATURES].reset_index(drop=True)
    model = _bundle["pipeline"]
    max_age = int(min(df["Vehicle_Age"].max(), 20))
    km_max = int(df["Km_Driven"].quantile(0.99))
    return {
        "age": effect_curve(model, X_ref, "Vehicle_Age", range(0, max_age + 1)),
        "km": effect_curve(model, X_ref, "Km_Driven", np.linspace(0, km_max, 16).round(-3)),
        "fuel": effect_curve(model, X_ref, "Fuel_Type", [f for f in ["Petrol", "Diesel", "CNG", "LPG"] if f in df["Fuel_Type"].unique()]),
        "transmission": effect_curve(model, X_ref, "Transmission", sorted(df["Transmission"].unique())),
        "seller": effect_curve(model, X_ref, "Seller_Type", sorted(df["Seller_Type"].unique())),
    }


def apply_filters(df: pd.DataFrame, brands, fuels, transmissions, sellers, age_range, price_range) -> pd.DataFrame:
    """Filter the dataframe (an empty multiselect means 'all')."""
    out = df
    if brands:
        out = out[out["Brand"].isin(brands)]
    if fuels:
        out = out[out["Fuel_Type"].isin(fuels)]
    if transmissions:
        out = out[out["Transmission"].isin(transmissions)]
    if sellers:
        out = out[out["Seller_Type"].isin(sellers)]
    out = out[out["Vehicle_Age"].between(*age_range)]
    out = out[out[PRICE].between(*price_range)]
    return out


# --------------------------------------------------------------------------- #
# Setup page (shown only when data / models are missing)
# --------------------------------------------------------------------------- #
def setup_page() -> None:
    hero("Car Price Prediction", "First-time setup", "One-time step")
    st.warning("The cleaned dataset and/or the trained model were not found. They are created by `python train.py`.")
    st.markdown("You can either run `python train.py` in your terminal, **or** press the button below. "
                "The dataset is downloaded automatically (no login needed) and the four models are trained. "
                "This takes about 2-4 minutes.")
    if st.button("Download data and train the models now", type="primary"):
        try:
            from train import run_pipeline
            with st.spinner("Downloading, cleaning and training - please wait..."):
                run_pipeline(fast=False, skip_eda=True)
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success("Done! Reloading the dashboard...")
            st.rerun()
        except Exception as exc:  # show a readable message instead of a stack trace
            st.error(f"Setup failed: {exc}")


# --------------------------------------------------------------------------- #
# PAGE A - Home
# --------------------------------------------------------------------------- #
def page_home(df: pd.DataFrame, report: dict, bundle: dict, comparison: dict) -> None:
    hero("Car Price Prediction Using Machine Learning",
         "An Interactive Machine Learning-Based Used Car Price Estimation System",
         "Oasis Infobyte Data Science Internship")
    st.write("Explore real used-car listings from CarDekho (India), see what drives prices, compare four "
             "machine-learning models and estimate the price of a car in seconds. Use the **sidebar** to move between pages.")

    top = df.loc[df[TARGET].idxmax()]
    low = df.loc[df[TARGET].idxmin()]
    cols = st.columns(5)
    cards = [
        ("Total car records", f"{len(df):,}", f"after cleaning ({report.get('raw_rows', len(df)):,} raw)", "🚘", PALETTE["primary"]),
        ("Features used", f"{len(FEATURES)}", f"{len(df.columns)} columns in cleaned data", "🧩", PALETTE["secondary"]),
        ("Average price", format_inr(df[TARGET].mean()), f"median {format_inr(df[TARGET].median())}", "💰", PALETTE["success"]),
        ("Highest price", format_inr(top[TARGET]), f"{top['Model']}, {int(top['Vehicle_Age'])} yrs old", "📈", PALETTE["accent"]),
        ("Lowest price", format_inr(low[TARGET]), f"{low['Model']}, {int(low['Vehicle_Age'])} yrs old", "📉", PALETTE["pink"]),
    ]
    for col, c in zip(cols, cards):
        col.markdown(metric_card(*c), unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([3, 2])
    with left:
        section("Price distribution", "Most cars are affordable; a few premium cars create a long tail on the right.")
        show_chart(eda.fig_price_distribution(df, nbins=60), "home_price")
    with right:
        section("Most listed brands", "Number of listings per brand.")
        show_chart(eda.fig_brand_distribution(df, top_n=10), "home_brand")

    section("Key dataset insights", "Calculated live from the cleaned data.")
    insights = eda.generate_insights(df)
    for row_start in range(0, 4, 4):
        cols = st.columns(4)
        for col, ins in zip(cols, insights[row_start:row_start + 4]):
            col.markdown(f'<div class="insight"><div class="it">{ins["icon"]} {ins["title"]}</div>'
                         f'<div class="tx">{html.escape(ins["text"])}</div></div>', unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns([3, 2])
    with c1:
        section("Price vs car age", "Median price at each age (bars show how many cars there are).")
        show_chart(eda.fig_depreciation(df), "home_depr")
    with c2:
        section("Dataset at a glance")
        info = get_dataset_info()
        m = bundle["metrics"]
        st.markdown(info_card("Data", bullets([
            f"Source: {info.get('name', 'CarDekho Used Car Data')}",
            f"Raw rows: <b>{report.get('raw_rows', '-'):,}</b> → clean rows: <b>{len(df):,}</b>",
            f"Prices in <b>Indian Rupees</b> (1 lakh = ₹ 1,00,000)",
            f"Target column: <b>Selling_Price</b>",
        ]), "🗂️", PALETTE["secondary"]), unsafe_allow_html=True)
        st.markdown(info_card("Best model", bullets([
            f"<b>{bundle['model_name']}</b>",
            f"R² on unseen test cars: <b>{m['R2']:.3f}</b>",
            f"Average error (MAE): <b>{format_inr(m['MAE'])}</b>",
        ]), "🏆", PALETTE["success"]), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# PAGE B - About Project
# --------------------------------------------------------------------------- #
def page_about(df: pd.DataFrame, report: dict, bundle: dict, comparison: dict) -> None:
    hero("About the Project", "Everything you need to understand this project in a few minutes", "Project guide")
    info = get_dataset_info()
    m = bundle["metrics"]
    results: pd.DataFrame = comparison["results"]

    st.markdown(info_card("1. Project Title", "<b>Car Price Prediction Using Machine Learning</b><br>"
                          "<i>An Interactive Machine Learning-Based Used Car Price Estimation System</i><br>"
                          "Developed as part of the <b>Oasis Infobyte Data Science Internship</b>.", "🚗"), unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(info_card("2. Project Overview",
                              "This project studies real used-car listings, finds out which factors move the price, trains and "
                              "compares four regression models, and wraps the best one in an easy dashboard where anyone can "
                              "enter a car's details and receive an estimated selling price.", "🔭", PALETTE["secondary"]), unsafe_allow_html=True)
    with c2:
        st.markdown(info_card("3. Problem Statement",
                              "Used-car prices vary widely and sellers and buyers often do not know what a fair price is. "
                              "The goal is to build a data-driven model that estimates the selling price of a used car from "
                              "details such as brand, age, kilometres driven, fuel, transmission and engine specifications.",
                              "❓", PALETTE["accent"]), unsafe_allow_html=True)

    st.markdown(info_card("4. Project Objectives", bullets([
        "Analyse used-car market data.", "Understand the factors that affect used-car prices.",
        "Clean and pre-process a real-world dataset.", "Perform exploratory data analysis (EDA).",
        "Apply feature engineering.", "Train multiple regression models.",
        "Compare the models with MAE, MSE, RMSE and R².", "Identify the most important price factors.",
        "Predict the estimated selling price from user inputs.", "Present everything through an interactive dashboard.",
    ]), "🎯", PALETTE["success"]), unsafe_allow_html=True)

    dictionary = [
        ("Brand", "Car manufacturer, e.g. Maruti, Hyundai, Honda"),
        ("Model", "Full car name (brand + model)"),
        ("Vehicle_Age", "Age of the car in years (provided by the dataset)"),
        ("Km_Driven", "Total distance driven in kilometres"),
        ("Km_Per_Year", "Engineered: Km_Driven ÷ max(age, 1)"),
        ("Fuel_Type", "Petrol, Diesel, CNG, LPG or Electric"),
        ("Transmission", "Manual or Automatic"),
        ("Seller_Type", "Dealer, Individual or Trustmark Dealer"),
        ("Mileage_kmpl", "Fuel-efficiency figure from the listing (unit follows the listing, km/l for most cars)"),
        ("Engine_cc", "Engine displacement in cc"),
        ("Max_Power_bhp", "Maximum power in bhp"),
        ("Seats", "Number of seats"),
        ("Selling_Price", "TARGET - listed selling price in Indian Rupees (₹)"),
    ]
    table_html = "<table style='width:100%;border-collapse:collapse;font-size:0.88rem'>" + "".join(
        f"<tr><td style='padding:3px 10px 3px 0;white-space:nowrap'><code>{c}</code></td><td style='padding:3px 0'>{d}</td></tr>"
        for c, d in dictionary) + "</table>"
    st.markdown(info_card("5. Dataset Description",
                          f"The cleaned dataset contains <b>{len(df):,} cars</b> (from {report.get('raw_rows', '-'):,} raw rows) and "
                          f"<b>{df['Brand'].nunique()} brands</b>. Each row is one used-car listing.<br><br>{table_html}<br>"
                          "<b>Note:</b> the dataset gives the car's <i>age</i> directly, so the manufacturing year is not available. "
                          "It also has no owner count or original (showroom) price column.", "🗃️"), unsafe_allow_html=True)

    source_lines = [
        f"<b>Dataset:</b> {info.get('name', 'CarDekho Used Car Data')}",
        f"<b>Author on Kaggle:</b> {info.get('author', '-')}",
        f"<b>Original data owner:</b> {info.get('original_data_owner', 'CarDekho.com')}",
        f"<b>Kaggle page:</b> <a href='{info.get('kaggle_page', '#')}' target='_blank'>{info.get('kaggle_page', '-')}</a>",
        f"<b>Download mirror (GitHub):</b> <a href='{info.get('github_mirror', '#')}' target='_blank'>{info.get('github_mirror', '-')}</a>",
        f"<b>Source actually used for this copy:</b> {info.get('source_used', 'not recorded')}"
        + (f" (downloaded {info['downloaded_at_utc']} UTC)" if info.get("downloaded_at_utc") else ""),
        f"<b>Currency:</b> {info.get('currency', 'INR (Indian Rupees)')}",
        f"<i>{info.get('note', '')}</i>",
    ]
    st.markdown(info_card("6. Dataset Source", bullets(source_lines), "🔗", PALETTE["secondary"]), unsafe_allow_html=True)

    tools = [("Python", "main programming language"), ("Pandas", "data loading, cleaning, feature engineering"),
             ("NumPy", "numerical computation"), ("Scikit-learn", "preprocessing pipelines, regression models, evaluation"),
             ("Matplotlib & Seaborn", "static statistical charts (assets/eda)"), ("Plotly", "interactive dashboard charts"),
             ("Streamlit", "the web dashboard"), ("Joblib", "saving / loading the trained model"), ("Git / GitHub", "version control and submission")]
    st.markdown(info_card("7. Tools and Technologies Used", bullets([f"<b>{t}</b> - {u}" for t, u in tools]), "🛠️", PALETTE["purple"]), unsafe_allow_html=True)

    best = bundle["model_name"]
    algo_text = {
        "Linear Regression": "fits a straight-line relationship; simple, fast and easy to interpret.",
        "Decision Tree": "asks a series of yes/no questions about the car; easy to follow but can over-fit.",
        "Random Forest": "averages many decision trees; robust and accurate.",
        "Gradient Boosting": "builds trees one after another, each fixing the previous errors; often the most accurate.",
    }
    algo_items = []
    for _, r in results.sort_values("R2", ascending=False).iterrows():
        star = " 🏆 <b>(best)</b>" if r["Model"] == best else ""
        algo_items.append(f"<b>{r['Model']}</b>{star} - {algo_text.get(r['Model'], '')} Test R² = {r['R2']:.3f}.")
    st.markdown(info_card("8. Machine Learning Algorithms", bullets(algo_items), "🤖", PALETTE["primary"]), unsafe_allow_html=True)

    steps = [
        "<b>Data collection</b> - automatic download of the CarDekho dataset (no login needed).",
        "<b>Cleaning</b> - consistent spellings, duplicate removal, validation of impossible values, missing-value check.",
        "<b>Outlier investigation</b> - IQR rule; genuine expensive cars are kept, impossible values removed.",
        "<b>EDA</b> - distributions, relationships, correlations.",
        "<b>Feature engineering</b> - kilometres per year, grouping of rare brands/models, log transforms.",
        "<b>Pre-processing pipeline</b> - imputation, one-hot encoding and scaling, fitted on training data only (no leakage).",
        "<b>Modelling</b> - 80:20 split (random_state = 42), four regressors tuned with cross-validation on the training set.",
        "<b>Evaluation</b> - MAE, MSE, RMSE and R² on the unseen test set; the lowest-RMSE model is selected.",
        "<b>Interpretation</b> - permutation feature importance, effect curves, residual analysis.",
        "<b>Deployment</b> - the full pipeline is saved with Joblib and used by this dashboard for predictions.",
    ]
    st.markdown(info_card("9. Project Methodology", "<ol>" + "".join(f"<li>{s}</li>" for s in steps) + "</ol>", "🧭", PALETTE["accent"]), unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(info_card("10. Expected Output", bullets([
            "A cleaned dataset and a documented cleaning report.",
            "EDA charts with plain-language observations.",
            "A comparison of four regression models with real metrics.",
            f"A saved best model (<b>{best}</b>, R² = {m['R2']:.3f} on test data).",
            "A feature-importance analysis of what drives price.",
            "An interactive tool that returns an estimated price for any car you describe.",
        ]), "📦", PALETTE["success"]), unsafe_allow_html=True)
    with c2:
        st.markdown(info_card("11. Real-World Applications", bullets([
            "Sellers deciding a reasonable asking price.", "Buyers checking whether a listing is over- or under-priced.",
            "Dealers pricing used stock quickly.", "Online marketplaces suggesting a price while a car is listed.",
            "Banks / insurers getting a quick valuation estimate.",
        ]), "🌍", PALETTE["secondary"]), unsafe_allow_html=True)

    st.markdown(info_card("12. Project Limitations", bullets([
        "Prices are <b>listing (asking) prices</b>, not necessarily the final price paid.",
        "The data is a snapshot from CarDekho at the time it was collected, so it may not match today's market.",
        "The data covers the Indian market only and has no information about condition, accident history, colour, city, variant/trim, or number of owners.",
        f"Brands with fewer than 5 listings were excluded ({sum(report.get('rare_brands_removed', {}).values())} rows), so ultra-luxury cars such as Ferrari or Rolls-Royce are not supported.",
        "Premium cars have fewer examples, so their estimates are less accurate than for common cars (see 'Error by price band' on the Model Performance page).",
        "Feature importance describes what the model relies on; it shows association, not proof that a factor <i>causes</i> a price change.",
        "The model is an estimate, not an official valuation.",
    ]), "⚠️", PALETTE["pink"]), unsafe_allow_html=True)

    st.markdown(info_card("13. Future Scope", bullets([
        "Collect fresh, dated listings regularly so the model can follow price trends over time.",
        "Add condition, location, variant and owner-count features.",
        "Try XGBoost / LightGBM and model-explanation tools such as SHAP.",
        "Provide prediction intervals with quantile regression.",
        "Deploy publicly (Streamlit Community Cloud) or expose the model as an API.",
        "Add a 'is this listing fairly priced?' checker and multi-car comparison.",
    ]), "🚀", PALETTE["purple"]), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# PAGE C - Dataset Explorer
# --------------------------------------------------------------------------- #
COLUMN_ROLES = {
    "Brand": "feature", "Model": "feature", "Vehicle_Age": "feature", "Km_Driven": "feature",
    "Km_Per_Year": "feature (engineered)", "Fuel_Type": "feature", "Transmission": "feature",
    "Seller_Type": "feature", "Mileage_kmpl": "feature", "Engine_cc": "feature", "Max_Power_bhp": "feature",
    "Seats": "feature", "Selling_Price": "TARGET (₹)", "Selling_Price_Lakh": "display only (₹ lakh)",
}


def filter_widgets(df: pd.DataFrame, prefix: str):
    """Shared filter controls; returns the filtered dataframe."""
    c1, c2, c3, c4 = st.columns(4)
    brands = c1.multiselect("Brand", sorted(df["Brand"].unique()), key=f"{prefix}_brand", placeholder="All brands",
                            help="Leave empty to include every brand.")
    fuels = c2.multiselect("Fuel type", sorted(df["Fuel_Type"].unique()), key=f"{prefix}_fuel", placeholder="All fuels")
    trans = c3.multiselect("Transmission", sorted(df["Transmission"].unique()), key=f"{prefix}_trans", placeholder="All")
    sellers = c4.multiselect("Seller type", sorted(df["Seller_Type"].unique()), key=f"{prefix}_seller", placeholder="All")
    c5, c6 = st.columns(2)
    amax = int(df["Vehicle_Age"].max())
    age_range = c5.slider("Car age (years)", 0, amax, (0, amax), key=f"{prefix}_age")
    pmax = float(np.ceil(df[PRICE].max()))
    price_range = c6.slider("Selling price (₹ lakh)", 0.0, pmax, (0.0, pmax), step=0.5, key=f"{prefix}_price")
    return apply_filters(df, brands, fuels, trans, sellers, age_range, price_range)


def page_explorer(df: pd.DataFrame, report: dict) -> None:
    hero("Dataset Explorer", "Browse, filter and download the cleaned dataset", "Data")
    with st.expander("Filters", expanded=True):
        filtered = filter_widgets(df, "ex")

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(metric_card("Rows shown", f"{len(filtered):,}", f"{100 * len(filtered) / len(df):.0f}% of the dataset", "🧮"), unsafe_allow_html=True)
    m2.markdown(metric_card("Dataset shape", f"{filtered.shape[0]:,} × {filtered.shape[1]}", "rows × columns", "📐", PALETTE["secondary"]), unsafe_allow_html=True)
    med = format_inr(filtered[TARGET].median()) if len(filtered) else "-"
    m3.markdown(metric_card("Median price", med, "of the filtered cars", "💰", PALETTE["success"]), unsafe_allow_html=True)
    m4.markdown(metric_card("Brands", f"{filtered['Brand'].nunique()}", "in the filtered data", "🏷️", PALETTE["accent"]), unsafe_allow_html=True)
    st.write("")

    if filtered.empty:
        st.warning("No cars match these filters. Try widening them.")
        return

    tab_prev, tab_cols, tab_miss, tab_stats, tab_clean = st.tabs(
        ["📋 Data preview", "🧱 Columns & data types", "❓ Missing values", "📈 Descriptive statistics", "🧹 Cleaning report"])

    with tab_prev:
        n = st.slider("Rows to display", 10, min(500, len(filtered)), min(50, len(filtered)), key="ex_rows") if len(filtered) > 10 else len(filtered)
        show_table(filtered.head(n), hide_index=True)
        st.caption("Click a column header to sort. Prices are in Indian Rupees; 'Selling_Price_Lakh' is the same price in lakh (÷ 100,000).")
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download filtered data (CSV)", filtered.to_csv(index=False).encode("utf-8"),
                           file_name="car_data_filtered.csv", mime="text/csv", key="dl_filtered")
        d2.download_button("⬇️ Download full cleaned dataset (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name="car_data_cleaned.csv", mime="text/csv", key="dl_full")

    with tab_cols:
        info = pd.DataFrame({
            "Column": filtered.columns,
            "Data type": [str(t) for t in filtered.dtypes],
            "Role": [COLUMN_ROLES.get(c, "") for c in filtered.columns],
            "Non-null": filtered.notna().sum().values,
            "Unique values": filtered.nunique().values,
            "Example": [str(filtered[c].iloc[0]) for c in filtered.columns],
        })
        show_table(info, hide_index=True)

    with tab_miss:
        raw_missing = report.get("raw_missing_values", {})
        miss = pd.DataFrame({"Column": filtered.columns, "Missing (cleaned data, filtered)": filtered.isna().sum().values})
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Cleaned data**")
            show_table(miss, hide_index=True)
            if filtered.isna().sum().sum() == 0:
                st.success("No missing values in the cleaned data.")
        with c2:
            st.markdown("**Raw data (before cleaning)**")
            show_table(pd.DataFrame({"Raw column": list(raw_missing), "Missing": list(raw_missing.values())}), hide_index=True)
        st.caption(report.get("missing_value_strategy", ""))

    with tab_stats:
        st.markdown("**Numeric columns**")
        num_cols = ["Vehicle_Age", "Km_Driven", "Km_Per_Year", "Mileage_kmpl", "Engine_cc", "Max_Power_bhp", "Seats", TARGET]
        show_table(filtered[num_cols].describe().T.round(2))
        st.markdown("**Categorical columns**")
        show_table(filtered[["Brand", "Model", "Fuel_Type", "Transmission", "Seller_Type"]].describe().T)

    with tab_clean:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw rows", f"{report.get('raw_rows', 0):,}")
        c2.metric("Duplicates removed", f"{report.get('duplicate_rows_removed', 0):,}")
        c3.metric("Invalid rows removed", f"{sum(report.get('invalid_rows_removed', {}).values()):,}")
        c4.metric("Final rows", f"{report.get('final_rows', 0):,}")
        st.markdown("**Validation rules (rows removed)**")
        show_table(pd.DataFrame({"Rule": list(report.get("invalid_rows_removed", {})),
                                 "Rows removed": list(report.get("invalid_rows_removed", {}).values())}), hide_index=True)
        rare = report.get("rare_brands_removed", {})
        st.markdown("**Rare brands excluded (scope rule)**")
        st.caption(report.get("rare_brand_rule", ""))
        if rare:
            show_table(pd.DataFrame({"Brand": list(rare), "Listings": list(rare.values())}), hide_index=True)
        st.markdown("**Inconsistent categories fixed** (distinct values before → after harmonising spelling)")
        cat = report.get("category_counts_before_after_harmonising", {})
        show_table(pd.DataFrame({"Column": list(cat), "Before": [v[0] for v in cat.values()], "After": [v[1] for v in cat.values()]}), hide_index=True)
        st.markdown("**Outlier investigation (1.5 × IQR rule - investigated, genuine values kept)**")
        out = report.get("outlier_summary_iqr", {})
        show_table(pd.DataFrame([{"Column": c, "Outliers": v["n_outliers"], "% of rows": v["pct_outliers"],
                                  "Lower fence": round(v["lower_fence"], 1), "Upper fence": round(v["upper_fence"], 1),
                                  "Min": round(v["min"], 1), "Max": round(v["max"], 1)} for c, v in out.items()]), hide_index=True)
        st.caption(report.get("outlier_policy", ""))
        st.markdown("**Columns dropped**")
        for col, why in report.get("columns_dropped", {}).items():
            st.write(f"- `{col}` - {why}")


# --------------------------------------------------------------------------- #
# PAGE D - Exploratory Data Analysis
# --------------------------------------------------------------------------- #
EDA_CHARTS = [
    "Selling price distribution", "Brand-wise price comparison", "Fuel type comparison", "Transmission comparison",
    "Seller type comparison", "Car age vs selling price", "Kilometres driven vs selling price",
    "Correlation heatmap", "Feature distribution", "Outlier box plots", "Brand distribution",
]


def page_eda(df: pd.DataFrame) -> None:
    hero("Exploratory Data Analysis", "Pick a chart, adjust the options and filters, and explore the market", "Analysis")
    with st.expander("Filters (apply to every chart)", expanded=False):
        data = filter_widgets(df, "eda")
    if data.empty:
        st.warning("No cars match these filters. Try widening them.")
        return
    st.caption(f"Showing **{len(data):,}** of {len(df):,} cars.")

    chart = st.selectbox("Choose a chart", EDA_CHARTS, help="Each chart answers a different question about used-car prices.")
    key = "eda_" + chart.replace(" ", "_")

    if chart == "Selling price distribution":
        c1, c2, c3 = st.columns(3)
        bins = c1.slider("Number of bins", 10, 120, 60)
        log_x = c2.checkbox("Log scale (x-axis)", value=False, help="Helps to see cheap and expensive cars together.")
        color = c3.selectbox("Colour by", ["None", "Fuel_Type", "Transmission", "Seller_Type"])
        show_chart(eda.fig_price_distribution(data, bins, log_x, None if color == "None" else color), key)
        st.info(f"Median price: **{lakh(data[PRICE].median())}** | Average: **{lakh(data[PRICE].mean())}** | "
                f"Maximum: **{lakh(data[PRICE].max())}**. When the average is above the median, a few expensive cars stretch the right tail.")

    elif chart == "Brand-wise price comparison":
        c1, c2 = st.columns(2)
        kind = c1.radio("Chart type", ["Box plot", "Median price", "Average price"], horizontal=True)
        top_n = c2.slider("Number of brands", 3, 20, 12)
        show_chart(eda.fig_brand_price(data, kind, top_n), key)
        st.caption("Only brands with at least 20 cars are compared, so that the comparison is reliable.")

    elif chart in ("Fuel type comparison", "Transmission comparison", "Seller type comparison"):
        column = {"Fuel type comparison": "Fuel_Type", "Transmission comparison": "Transmission", "Seller type comparison": "Seller_Type"}[chart]
        kind = st.radio("Chart type", ["Box plot", "Violin", "Median price", "Average price", "Number of cars"], horizontal=True)
        show_chart(eda.fig_category_comparison(data, column, kind), key)
        summary = data.groupby(column)[PRICE].agg(Cars="size", Median="median", Average="mean").round(2).sort_values("Median", ascending=False)
        show_table(summary.rename(columns={"Median": "Median price (₹ lakh)", "Average": "Average price (₹ lakh)"}))
        st.caption("Categories with very few cars (for example Electric) should be read with caution.")

    elif chart == "Car age vs selling price":
        c1, c2 = st.columns(2)
        color = c1.selectbox("Colour by", ["Fuel_Type", "Transmission", "Seller_Type", "Brand"])
        log_y = c2.checkbox("Log scale (price)", value=False)
        show_chart(eda.fig_age_vs_price(data, color, log_y), key)
        st.caption("The dark line is the median price at each age. A smooth fall shows how cars lose value as they get older.")

    elif chart == "Kilometres driven vs selling price":
        c1, c2, c3 = st.columns(3)
        color = c1.selectbox("Colour by", ["Transmission", "Fuel_Type", "Seller_Type", "Brand"])
        log_y = c2.checkbox("Log scale (price)", value=False)
        clip = c3.checkbox("Hide the top 1% kilometres", value=True, help="A few cars have extremely high readings that squash the chart.")
        show_chart(eda.fig_km_vs_price(data, color, log_y, clip), key)
        st.caption("The relationship is weaker than for age, because older cars have simply driven more kilometres.")

    elif chart == "Correlation heatmap":
        cols = st.multiselect("Columns", eda.NUMERIC_COLUMNS + [PRICE], default=eda.NUMERIC_COLUMNS + [PRICE],
                              format_func=lambda c: eda.LABELS.get(c, c))
        method = st.radio("Method", ["spearman", "pearson"], horizontal=True,
                          help="Spearman works on ranks, so it is not distorted by very expensive cars. Pearson measures straight-line relationships.")
        if len(cols) < 2:
            st.warning("Select at least two columns.")
        else:
            show_chart(eda.fig_correlation_heatmap(data, cols, method), key)
            st.caption("Values near +1 / -1 mean a strong positive / negative relationship; values near 0 mean little relationship.")

    elif chart == "Feature distribution":
        feature_options = ["Vehicle_Age", "Km_Driven", "Km_Per_Year", "Mileage_kmpl", "Engine_cc", "Max_Power_bhp", "Seats",
                           "Fuel_Type", "Transmission", "Seller_Type", "Brand"]
        c1, c2 = st.columns(2)
        feature = c1.selectbox("Feature", feature_options, format_func=lambda c: eda.LABELS.get(c, c))
        color = c2.selectbox("Colour by", ["None", "Fuel_Type", "Transmission", "Seller_Type"])
        show_chart(eda.fig_feature_distribution(data, feature, None if color == "None" else color), key)

    elif chart == "Outlier box plots":
        cols = st.multiselect("Columns", [PRICE, "Vehicle_Age", "Km_Driven", "Mileage_kmpl", "Engine_cc", "Max_Power_bhp", "Km_Per_Year"],
                              default=[PRICE, "Vehicle_Age", "Km_Driven", "Mileage_kmpl", "Engine_cc", "Max_Power_bhp"],
                              format_func=lambda c: eda.LABELS.get(c, c))
        if cols:
            show_chart(eda.fig_outlier_boxplots(data, cols), key)
            st.caption("Dots beyond the whiskers are statistical outliers (1.5 × IQR). Genuine premium cars are kept in the data; "
                       "only impossible values were removed during cleaning.")
        else:
            st.warning("Select at least one column.")

    elif chart == "Brand distribution":
        top_n = st.slider("Number of brands", 5, 30, 15)
        show_chart(eda.fig_brand_distribution(data, top_n), key)


# --------------------------------------------------------------------------- #
# PAGE E - Model Performance
# --------------------------------------------------------------------------- #
def page_models(df: pd.DataFrame, bundle: dict, comparison: dict) -> None:
    hero("Model Performance", "How four regression algorithms compare on cars the models have never seen", "Machine learning")
    results: pd.DataFrame = comparison["results"].copy()
    best = comparison["best_model_name"]
    y_test = np.asarray(comparison["y_test"])
    preds = comparison["predictions"]
    m = bundle["metrics"]

    if comparison.get("fast_mode"):
        st.warning("These models were trained in --fast mode (tiny hyper-parameter grids). Run `python train.py` for the full training.")

    cols = st.columns(5)
    cards = [
        ("Best model", best, "lowest test RMSE", "🏆", PALETTE["success"]),
        ("R² (test)", f"{m['R2']:.3f}", "1.0 = perfect", "🎯", PALETTE["primary"]),
        ("MAE (test)", format_inr(m["MAE"]), "average absolute error", "📏", PALETTE["secondary"]),
        ("RMSE (test)", format_inr(m["RMSE"]), "penalises big misses", "📐", PALETTE["accent"]),
        ("Cross-validated R²", f"{m['CV_R2']:.3f}", "on the training data", "🔁", PALETTE["purple"]),
    ]
    for col, c in zip(cols, cards):
        col.markdown(metric_card(*c), unsafe_allow_html=True)

    section("All trained models", "Every number below was measured on the 20% of cars held back for testing (except the CV and Train columns).")
    display = results[["Model", "MAE", "MSE", "RMSE", "R2", "CV_R2", "Train_R2"]].rename(
        columns={"R2": "R²", "CV_R2": "CV R²", "Train_R2": "Train R²", "MAE": "MAE (₹)", "RMSE": "RMSE (₹)", "MSE": "MSE (₹²)"})
    try:
        styled = (display.style
                  .format({"MAE (₹)": lambda v: indian_grouping(v), "RMSE (₹)": lambda v: indian_grouping(v), "MSE (₹²)": "{:.3e}",
                           "R²": "{:.4f}", "CV R²": "{:.4f}", "Train R²": "{:.4f}"})
                  .highlight_max(subset=["R²"], color="#D1FAE5")
                  .highlight_min(subset=["MAE (₹)", "RMSE (₹)", "MSE (₹²)"], color="#D1FAE5"))
        show_table(styled, hide_index=True)
    except Exception:  # Styler needs jinja2; fall back to a plain table
        show_table(display, hide_index=True)
    with st.expander("How was the evaluation done?"):
        st.markdown(
            f"- **Split:** 80% training / 20% testing (`random_state={comparison.get('random_state', 42)}`).\n"
            "- **Tuning:** small hyper-parameter grids, scored with 3-fold cross-validation on the *training* data only.\n"
            "- **Selection rule:** the model with the lowest RMSE on the test set is chosen as the best model.\n"
            "- **Target:** models learn log(price) and the prediction is converted back to rupees, because prices are very skewed.\n"
            "- **Metrics:** MAE = average error; MSE/RMSE penalise large errors more; R² = share of price variation explained.\n"
            "- **Over-fitting check:** compare *Train R²* with test *R²*. A large gap (e.g. Decision Tree, Random Forest) means the model "
            "memorises the training cars more than it generalises.")

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        ["📊 Model comparison", "🎯 Actual vs predicted", "📉 Residual analysis", "🧬 Feature importance", "💵 Error by price band", "⚙️ Best parameters"])

    with tab1:
        metric = st.radio("Metric", ["R2", "MAE", "RMSE", "MSE"], horizontal=True, key="cmp_metric",
                          format_func=lambda x: {"R2": "R²"}.get(x, x))
        show_chart(eda.fig_model_comparison(results, metric), "model_cmp")

    with tab2:
        name = st.selectbox("Model", results["Model"].tolist(), index=results["Model"].tolist().index(best), key="avp_model")
        show_chart(eda.fig_actual_vs_predicted(y_test, preds[name], name), "avp")
        st.caption("Each dot is one test car. Dots close to the dashed line were predicted accurately.")

    with tab3:
        name = st.selectbox("Model", results["Model"].tolist(), index=results["Model"].tolist().index(best), key="res_model")
        show_chart(eda.fig_residuals(y_test, preds[name], name), "resid")
        resid = y_test - np.asarray(preds[name])
        ape = np.abs(resid) / y_test
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Average residual", format_inr(resid.mean()), help="Near zero means no systematic over- or under-pricing.")
        c2.metric("Residual spread (std)", format_inr(resid.std()))
        c3.metric("Median % error", f"{100 * np.median(ape):.1f}%")
        c4.metric("Cars within ±20%", f"{100 * np.mean(ape <= 0.2):.0f}%")
        st.caption("Residual = actual price − predicted price. A good model has residuals centred on zero without a clear pattern; "
                   "the spread typically widens for expensive cars.")

    with tab4:
        importance = comparison["importance"]
        show_chart(eda.fig_feature_importance(importance), "importance")
        top3 = importance.head(3)
        st.success("**In simple words:** the three factors the " + best + " model relies on most are "
                   + ", ".join(f"**{r.Label}** ({r['Share_%']:.0f}%)" for _, r in top3.iterrows())
                   + ". Importance = how much the test R² drops if that column is shuffled randomly.")
        show_table(importance[["Label", "Importance", "Std", "Share_%"]].rename(
            columns={"Label": "Feature", "Importance": "R² drop when shuffled", "Std": "Std (10 shuffles)", "Share_%": "Share (%)"}).round(4), hide_index=True)

    with tab5:
        bands = pd.cut(y_test / 1e5, bins=[0, 3, 6, 10, 20, np.inf], labels=["< ₹3 lakh", "₹3-6 lakh", "₹6-10 lakh", "₹10-20 lakh", "> ₹20 lakh"])
        p = np.asarray(preds[best])
        frame = pd.DataFrame({"band": bands, "abs_err": np.abs(y_test - p), "ape": np.abs(y_test - p) / y_test})
        band_tbl = frame.groupby("band", observed=True).agg(Cars=("abs_err", "size"), MAE=("abs_err", "mean"), Median_pct_error=("ape", "median")).reset_index()
        band_tbl["MAE"] = band_tbl["MAE"].map(format_inr)
        band_tbl["Median_pct_error"] = (100 * band_tbl["Median_pct_error"]).round(1).astype(str) + "%"
        show_table(band_tbl.rename(columns={"band": "Actual price band", "Median_pct_error": "Median % error"}), hide_index=True)
        st.caption(f"Accuracy of the best model ({best}) in each price range of the test set. Expensive cars are rarer in the data, so they are harder to predict.")

    with tab6:
        rows = [{"Model": n, "Best hyper-parameters (found by cross-validation)": str(p) if p else "none (no tuning needed)"}
                for n, p in comparison["best_params"].items()]
        show_table(pd.DataFrame(rows), hide_index=True)
        st.caption(f"Saved bundle: trained {bundle['trained_at']} with scikit-learn {bundle['sklearn_version']} on {bundle['n_train']:,} cars; tested on {bundle['n_test']:,}.")


# --------------------------------------------------------------------------- #
# PAGE F - Car Price Prediction
# --------------------------------------------------------------------------- #
def clip(value: float, lo: float, hi: float) -> float:
    return float(min(max(value, lo), hi))


def page_predict(df: pd.DataFrame, bundle: dict, comparison: dict, mtime: float) -> None:
    hero("Car Price Prediction", "Describe the car and get an estimated selling price from the trained model", "Prediction")
    bounds = bundle["bounds"]
    defaults = get_model_defaults(mtime)
    cats = bounds["categories"]
    num = bounds["numeric"]

    st.markdown(f"<div class='section-sub'>Prices are in <b>Indian Rupees (₹)</b>; 1 lakh = ₹ 1,00,000. The form is pre-filled with the "
                f"typical specification of the car model you pick - change anything you know.</div>", unsafe_allow_html=True)

    brand_order = df["Brand"].value_counts().index.tolist()
    left, right = st.columns([5, 4], gap="large")

    with left:
        st.markdown("#### 🚘 Car details")
        c1, c2 = st.columns(2)
        brand = c1.selectbox("Brand", brand_order, key="p_brand", help="Manufacturer of the car.")
        model_name = c2.selectbox("Car model", bounds["brand_to_models"][brand], key="p_model", help="Specific model, e.g. 'Hyundai Creta'.")
        d = defaults[model_name]
        k = lambda name: f"{name}__{model_name}"  # widget keys depend on the model so defaults refresh when it changes

        c1, c2 = st.columns(2)
        age = c1.slider("Car age (years)", 0, int(num["Vehicle_Age"]["max"]), int(clip(round(d["Vehicle_Age"]), 0, num["Vehicle_Age"]["max"])),
                        key=k("age"), help="How many years old the car is (0 = brand new).")
        km = c2.number_input("Kilometres driven", min_value=0, max_value=1_000_000, value=int(clip(round(d["Km_Driven"], -3), 0, 1_000_000)),
                             step=1000, key=k("km"), help="Odometer reading in kilometres.")
        c1, c2, c3 = st.columns(3)
        fuel = c1.selectbox("Fuel type", cats["Fuel_Type"], index=cats["Fuel_Type"].index(d["Fuel_Type"]), key=k("fuel"))
        trans = c2.selectbox("Transmission", cats["Transmission"], index=cats["Transmission"].index(d["Transmission"]), key=k("trans"))
        seller = c3.selectbox("Seller type", cats["Seller_Type"], index=cats["Seller_Type"].index(d["Seller_Type"]), key=k("seller"),
                              help="Dealer, individual owner or Trustmark (certified) dealer.")
        st.markdown("#### ⚙️ Specifications")
        c1, c2 = st.columns(2)
        mileage = c1.number_input("Mileage (km/l)", min_value=1.0, max_value=60.0, value=clip(d["Mileage_kmpl"], 1.0, 60.0), step=0.1,
                                  key=k("mil"), help="Fuel-efficiency figure from the car's specification.")
        engine = c2.number_input("Engine size (cc)", min_value=500, max_value=7000, value=int(clip(d["Engine_cc"], 500, 7000)), step=50,
                                 key=k("eng"), help="Engine displacement in cubic centimetres.")
        c1, c2 = st.columns(2)
        power = c1.number_input("Maximum power (bhp)", min_value=20.0, max_value=700.0, value=clip(d["Max_Power_bhp"], 20.0, 700.0), step=1.0,
                                key=k("pow"), help="Peak engine power in brake horsepower.")
        seat_options = sorted(int(s) for s in df["Seats"].unique())
        seats = c2.selectbox("Seats", seat_options, index=seat_options.index(int(d["Seats"])) if int(d["Seats"]) in seat_options else 0,
                             key=k("seats"))
        st.caption(f"Based on {d['n_records']:,} listings of this model in the dataset.")
        go = st.button("🔮 Predict Price", type="primary", key="predict_btn")

    inputs = {"Brand": brand, "Model": model_name, "Fuel_Type": fuel, "Seller_Type": seller, "Transmission": trans,
              "Vehicle_Age": age, "Km_Driven": km, "Mileage_kmpl": mileage, "Engine_cc": engine, "Max_Power_bhp": power, "Seats": seats}

    if go:
        try:
            st.session_state["last_prediction"] = {"inputs": dict(inputs), "result": predict_price(bundle, inputs)}
        except ValueError as exc:
            st.session_state.pop("last_prediction", None)
            with right:
                st.error(f"Please check the inputs: {exc}")

    with right:
        last = st.session_state.get("last_prediction")
        if not last:
            st.markdown(info_card("How it works", bullets([
                "Choose the brand and model - the form fills in typical values.",
                "Adjust age, kilometres, fuel, transmission and specs.",
                "Press <b>Predict Price</b> to get an estimate from the saved best model "
                f"(<b>{bundle['model_name']}</b>, R² = {bundle['metrics']['R2']:.2f} on test data).",
            ]), "💡", PALETTE["secondary"]), unsafe_allow_html=True)
        else:
            result, used = last["result"], last["inputs"]
            if used != inputs:
                st.info("The inputs changed since this prediction - press **Predict Price** again to update it.")
            st.markdown(f'<div class="price-card"><div class="pc-label">Estimated selling price</div>'
                        f'<div class="pc-value">{format_inr(result["price"])}</div>'
                        f'<div class="pc-sub">{format_inr_full(result["price"])}</div>'
                        f'<div class="pc-sub" style="margin-top:8px">Likely range: {format_inr(result["low"])} - {format_inr(result["high"])}</div></div>',
                        unsafe_allow_html=True)
            st.caption(f"Range = ±{100 * result['pct']:.0f}%: on test cars, about 80% of the {bundle['model_name']} model's predictions were that close or closer to the actual price.")
            for w in result["warnings"]:
                st.warning(w)
            seen = df[df["Model"] == used["Model"]]
            if len(seen) and used["Fuel_Type"] not in set(seen["Fuel_Type"]):
                st.warning(f"No {used['Model']} with {used['Fuel_Type']} fuel exists in the dataset, so this estimate is less reliable.")
            if len(seen) and used["Transmission"] not in set(seen["Transmission"]):
                st.warning(f"No {used['Model']} with {used['Transmission']} transmission exists in the dataset, so this estimate is less reliable.")

    last = st.session_state.get("last_prediction")
    if not last:
        return
    result, used = last["result"], last["inputs"]

    st.markdown("---")
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        section("Selected car details")
        detail_rows = [(FEATURE_LABELS[f], used[f]) for f in
                       ["Brand", "Model", "Vehicle_Age", "Km_Driven", "Fuel_Type", "Transmission", "Seller_Type", "Mileage_kmpl", "Engine_cc", "Max_Power_bhp", "Seats"]]
        detail = pd.DataFrame(detail_rows, columns=["Detail", "Value"])
        detail["Value"] = detail["Value"].map(lambda v: f"{v:,}" if isinstance(v, (int, np.integer)) else (f"{v:,.1f}" if isinstance(v, float) else str(v)))
        show_table(detail, hide_index=True)

        section("What if...?", "The same car with one change, priced by the same model.")
        scenarios: list[tuple[str, dict]] = []
        if used["Vehicle_Age"] > 0:
            scenarios.append(("1 year newer", {**used, "Vehicle_Age": used["Vehicle_Age"] - 1}))
        scenarios.append(("1 year older", {**used, "Vehicle_Age": used["Vehicle_Age"] + 1}))
        scenarios.append(("20,000 km fewer driven", {**used, "Km_Driven": max(used["Km_Driven"] - 20000, 0)}))
        scenarios.append(("20,000 km more driven", {**used, "Km_Driven": used["Km_Driven"] + 20000}))
        other_t = "Automatic" if used["Transmission"] == "Manual" else "Manual"
        scenarios.append((f"{other_t} transmission instead", {**used, "Transmission": other_t}))
        rows = []
        for label, scenario in scenarios:
            try:
                p = predict_price(bundle, scenario)["price"]
                rows.append({"Change": label, "Estimated price": format_inr(p), "Difference": f"{'+' if p >= result['price'] else '−'}{format_inr(abs(p - result['price']))}",
                             "Change %": f"{100 * (p - result['price']) / result['price']:+.1f}%"})
            except ValueError:
                continue
        show_table(pd.DataFrame(rows), hide_index=True)
        st.caption("Estimates, not guarantees: the model learns patterns from listings, so a small change can occasionally move the price by an unexpected amount.")

    with c2:
        section("What drives the price?", f"The factors the {bundle['model_name']} model relies on most, with your car's values.")
        importance = comparison["importance"].head(6)
        typical = {"Vehicle_Age": df["Vehicle_Age"].median(), "Km_Driven": df["Km_Driven"].median(), "Max_Power_bhp": df["Max_Power_bhp"].median(),
                   "Engine_cc": df["Engine_cc"].median(), "Mileage_kmpl": df["Mileage_kmpl"].median(), "Seats": df["Seats"].median()}
        rows = []
        for _, r in importance.iterrows():
            feat = r["Feature"]
            if feat in typical:
                yours, typ = f"{used[feat]:,.0f}" if feat != "Mileage_kmpl" else f"{used[feat]:.1f}", f"{typical[feat]:,.0f}" if feat != "Mileage_kmpl" else f"{typical[feat]:.1f}"
            elif feat in used:
                yours, typ = str(used[feat]), "-"
            else:
                yours, typ = "(calculated)", "-"
            rows.append({"Factor": r["Label"], "Importance": f"{r['Share_%']:.0f}%", "Your car": yours, "Typical car in data": typ})
        show_table(pd.DataFrame(rows), hide_index=True)
        st.caption("'Importance' is each factor's share of the model's reliance (permutation importance on test data). It shows what the model uses, not a cause-and-effect rule.")

        section("Similar cars in the dataset", "Real listings for context.")
        similar = df[(df["Model"] == used["Model"]) & (df["Vehicle_Age"].between(used["Vehicle_Age"] - 1, used["Vehicle_Age"] + 1))]
        scope = f"{used['Model']} aged {max(used['Vehicle_Age'] - 1, 0)}-{used['Vehicle_Age'] + 1} years"
        if len(similar) < 5:
            similar = df[df["Model"] == used["Model"]]
            scope = f"all {used['Model']} listings"
        if len(similar) >= 3:
            st.write(f"**{len(similar):,}** listings ({scope}): median **{format_inr(similar[TARGET].median())}**, "
                     f"middle half between **{format_inr(similar[TARGET].quantile(.25))}** and **{format_inr(similar[TARGET].quantile(.75))}**.")
            show_chart(eda.fig_age_vs_price(similar, "Fuel_Type", False, 1500), "pred_similar")
        else:
            st.info("Too few similar listings in the dataset for a comparison.")


# --------------------------------------------------------------------------- #
# PAGE G - Project Insights
# --------------------------------------------------------------------------- #
def page_insights(df: pd.DataFrame, bundle: dict, comparison: dict, mtime: float) -> None:
    hero("Project Insights", "What the data and the model tell us about used-car prices", "Findings")
    results: pd.DataFrame = comparison["results"]
    importance: pd.DataFrame = comparison["importance"]
    best = comparison["best_model_name"]
    m = bundle["metrics"]
    effects = compute_effects(bundle, mtime)

    section("🏆 Best-performing algorithm")
    ranking = results.sort_values("RMSE")
    runner = ranking.iloc[1] if len(ranking) > 1 else None
    text = [f"<b>{best}</b> achieved the lowest test RMSE ({format_inr(m['RMSE'])}) and an R² of <b>{m['R2']:.3f}</b>, i.e. it explains about {100 * m['R2']:.0f}% of the variation in prices of unseen cars.",
            f"Its average absolute error (MAE) is <b>{format_inr(m['MAE'])}</b>; the median error is {100 * bundle['error_stats']['median_abs_pct_error']:.1f}% of the price."]
    if runner is not None:
        text.append(f"Runner-up: <b>{runner['Model']}</b> (R² {runner['R2']:.3f}). Linear Regression R²: "
                    f"{results.loc[results['Model'] == 'Linear Regression', 'R2'].iloc[0]:.3f} - the gap shows how much non-linear patterns matter.")
    st.markdown(info_card("Result", bullets(text), "🤖", PALETTE["success"]), unsafe_allow_html=True)

    section("🧬 Factors affecting car prices", "Permutation importance on the test set - the bigger the bar, the more the model depends on that factor.")
    show_chart(eda.fig_feature_importance(importance), "ins_importance")
    top = importance.head(4)
    st.info("**Most important features:** " + "; ".join(f"**{r.Label}** ({r['Share_%']:.0f}%)" for _, r in top.iterrows())
            + ". Power and size tell the model what kind of car it is, while age and kilometres say how much it has aged and been used.")

    section("📉 Price trends based on car age")
    c1, c2 = st.columns(2)
    with c1:
        show_chart(eda.fig_depreciation(df), "ins_depr")
        st.caption("What the raw data shows: median listing price at each age.")
    with c2:
        show_chart(eda.fig_effect_curve(effects["age"], "Vehicle_Age", "Model-estimated price when only the age changes", "Car age (years)"), "ins_age_curve")
        st.caption("What the model says: average predicted price for a sample of real cars if all of them were exactly this old.")
    age_curve = effects["age"].set_index("Vehicle_Age")["Predicted_Price"]
    if 0 in age_curve.index and 5 in age_curve.index and 10 in age_curve.index:
        st.write(f"According to the model, the typical car is worth about **{format_inr(age_curve[0])}** when new, **{format_inr(age_curve[5])}** at 5 years "
                 f"and **{format_inr(age_curve[10])}** at 10 years, holding everything else as in the dataset.")

    section("🛣️ Effect of kilometres driven")
    c1, c2 = st.columns([3, 2])
    with c1:
        show_chart(eda.fig_effect_curve(effects["km"], "Km_Driven", "Model-estimated price when only the kilometres change", "Kilometres driven"), "ins_km_curve")
    with c2:
        km_curve = effects["km"]
        drop = 100 * (km_curve["Predicted_Price"].iloc[0] - km_curve["Predicted_Price"].iloc[-1]) / km_curve["Predicted_Price"].iloc[0]
        st.markdown(info_card("In simple words", bullets([
            f"Going from {int(km_curve['Km_Driven'].iloc[0]):,} to {int(km_curve['Km_Driven'].iloc[-1]):,} km lowers the estimated price by about <b>{drop:.0f}%</b>, other details unchanged.",
            "The effect of kilometres is smaller than the effect of age, and the two overlap in the raw data.",
        ]), "💡", PALETTE["secondary"]), unsafe_allow_html=True)

    section("⛽ Fuel, transmission and seller impact", "Average model-estimated price when every car in a sample is given the same fuel / transmission / seller type.")
    c1, c2, c3 = st.columns(3)
    with c1:
        show_chart(eda.fig_category_effect(effects["fuel"], "Fuel_Type", "Fuel type"), "ins_fuel")
    with c2:
        show_chart(eda.fig_category_effect(effects["transmission"], "Transmission", "Transmission"), "ins_trans")
    with c3:
        show_chart(eda.fig_category_effect(effects["seller"], "Seller_Type", "Seller type"), "ins_seller")
    st.caption("These bars isolate each factor using the model, so they are smaller than the raw median differences you see in EDA, where fuel, size and age are mixed together. "
               "CNG/LPG bars rest on few listings.")

    section("🏷️ Brand-wise trends")
    c1, c2 = st.columns([3, 2])
    with c1:
        show_chart(eda.fig_brand_price(df, "Median price", 14), "ins_brand")
    with c2:
        counts = df["Brand"].value_counts()
        big = counts[counts >= 50].index
        brand_tbl = df[df["Brand"].isin(big)].groupby("Brand").agg(Listings=(TARGET, "size"), Median_price=(PRICE, "median"), Median_age=("Vehicle_Age", "median")).sort_values("Median_price", ascending=False)
        brand_tbl["Median_price"] = brand_tbl["Median_price"].map(lambda v: f"₹ {v:.2f} lakh")
        show_table(brand_tbl.rename(columns={"Median_price": "Median price", "Median_age": "Median age (yrs)"}))
        st.caption("Brands with 50+ listings.")

    section("📝 Important EDA observations")
    insights = eda.generate_insights(df)
    for start in range(0, len(insights), 4):
        cols = st.columns(4)
        for col, ins in zip(cols, insights[start:start + 4]):
            col.markdown(f'<div class="insight"><div class="it">{ins["icon"]} {ins["title"]}</div><div class="tx">{html.escape(ins["text"])}</div></div>', unsafe_allow_html=True)
        st.write("")


# --------------------------------------------------------------------------- #
# Main - navigation
# --------------------------------------------------------------------------- #
PAGES = ["🏠 Home", "📘 About Project", "🗂️ Dataset Explorer", "📊 Exploratory Analysis", "🤖 Model Performance", "🔮 Price Prediction", "💡 Project Insights"]


def main() -> None:
    ready = CLEAN_DATA_PATH.exists() and BEST_MODEL_PATH.exists() and COMPARISON_PATH.exists()
    with st.sidebar:
        st.markdown('<div class="side-brand">🚗 Car Price<br>Prediction</div><div class="side-sub">Used-car price estimation with machine learning</div>',
                    unsafe_allow_html=True)
        st.markdown("---")
        page = st.radio("Navigate", PAGES, label_visibility="collapsed")
        st.markdown("---")

    if not ready:
        setup_page()
        return

    try:
        mtime = max(CLEAN_DATA_PATH.stat().st_mtime, BEST_MODEL_PATH.stat().st_mtime, COMPARISON_PATH.stat().st_mtime)
        df = load_clean_data(CLEAN_DATA_PATH.stat().st_mtime)
        report = load_cleaning_report(CLEANING_REPORT_PATH.stat().st_mtime if CLEANING_REPORT_PATH.exists() else 0.0)
        bundle = get_bundle(BEST_MODEL_PATH.stat().st_mtime)
        comparison = get_comparison(COMPARISON_PATH.stat().st_mtime)
    except Exception as exc:
        st.error(f"Could not load the project files: {exc}")
        st.info("Delete the `models` folder contents and run `python train.py` again.")
        return

    with st.sidebar:
        m = bundle["metrics"]
        st.markdown(f'<div class="side-stat">📦 <b>{len(df):,}</b> cars<br>🏆 <b>{bundle["model_name"]}</b><br>🎯 Test R²: <b>{m["R2"]:.3f}</b><br>💱 Prices in ₹ (INR)</div>',
                    unsafe_allow_html=True)

    if page == PAGES[0]:
        page_home(df, report, bundle, comparison)
    elif page == PAGES[1]:
        page_about(df, report, bundle, comparison)
    elif page == PAGES[2]:
        page_explorer(df, report)
    elif page == PAGES[3]:
        page_eda(df)
    elif page == PAGES[4]:
        page_models(df, bundle, comparison)
    elif page == PAGES[5]:
        page_predict(df, bundle, comparison, mtime)
    else:
        page_insights(df, bundle, comparison, mtime)

    st.markdown('<div class="footer">Car Price Prediction · Oasis Infobyte Data Science Internship · Data: CarDekho (via Kaggle) · '
                'Estimates are for learning purposes, not an official valuation.</div>', unsafe_allow_html=True)


main()
