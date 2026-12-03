"""
app.py - Sales Prediction Dashboard (Streamlit)
===============================================
Run from the project root with:   streamlit run app.py

If trained models / data are missing (or were trained with a different
scikit-learn version) the app runs the training pipeline automatically.
"""

from __future__ import annotations

import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

import eda
from model import (load_best_model, load_comparison, load_metadata,
                   predict_dataframe, predict_sales, validate_inputs)
from utils import (BUDGET_UNIT, CLEAN_CSV, COMPARISON_CSV, FEATURE_COLORS,
                   FEATURES, MODEL_NAMES, PREDICTIONS_CSV, RAW_CSV,
                   SALES_UNIT, TARGET, TREE_MODELS, UNIT_NOTE, load_json,
                   missing_artifacts, sklearn_version_matches, CLEANING_REPORT_JSON,
                   SOURCE_JSON, IMPORTANCE_CSV)

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Sales Prediction | Advertising Analytics",
                   page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

CAUTION = ("Predictions are based on one small public data set (200 markets) and "
           "are estimates of patterns in that data. They are not guaranteed "
           "real-world sales forecasts.")

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
CSS = """
<style>
html, body, [class*="css"] { font-family: 'Segoe UI', Inter, Arial, sans-serif; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }
h1, h2, h3 { color: #2D3436; letter-spacing: -0.3px; }
section[data-testid="stSidebar"] > div { background: linear-gradient(180deg,#2D1B69 0%,#4B2FB5 55%,#6C5CE7 100%); }
section[data-testid="stSidebar"] * { color: #F4F1FF !important; }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.25); }
.brand { font-size: 1.35rem; font-weight: 800; line-height: 1.2; }
.brand small { display:block; font-weight:400; font-size:.78rem; opacity:.85; margin-top:4px; }
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: rgba(255,255,255,.08); border-radius: 12px; padding: 9px 12px;
    margin-bottom: 6px; transition: all .15s; width: 100%; }
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: rgba(255,255,255,.2); }
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: #FFFFFF; box-shadow: 0 4px 14px rgba(0,0,0,.25); }
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * { color: #4B2FB5 !important; font-weight: 700; }
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }
.hero { background: linear-gradient(120deg,#6C5CE7 0%,#0984E3 55%,#00B894 100%);
    border-radius: 22px; padding: 38px 42px; color: #fff; margin-bottom: 22px;
    box-shadow: 0 12px 30px rgba(108,92,231,.28); }
.hero h1 { color:#fff; font-size: 2.3rem; margin: 0 0 6px 0; }
.hero p { font-size: 1.08rem; opacity: .95; margin: 0; max-width: 820px; }
.hero .tag { display:inline-block; background: rgba(255,255,255,.2); border-radius: 20px;
    padding: 4px 14px; font-size: .8rem; margin-bottom: 14px; }
.kpi { background:#fff; border-radius:16px; padding:18px 20px; box-shadow:0 4px 16px rgba(45,52,54,.07); height:100%; }
.kpi-label { font-size:.78rem; text-transform:uppercase; letter-spacing:.8px; color:#636E72; font-weight:600; }
.kpi-value { font-size:1.85rem; font-weight:800; color:#2D3436; margin-top:2px; line-height:1.2; }
.kpi-sub { font-size:.8rem; color:#636E72; margin-top:2px; }
.card { background:#fff; border-radius:16px; padding:20px 24px; box-shadow:0 4px 16px rgba(45,52,54,.07); margin-bottom:14px; }
.card h4 { margin-top:0; color:#4B2FB5; }
.note { background:#EEF1FF; border-left:5px solid #6C5CE7; border-radius:10px; padding:12px 16px; font-size:.92rem; margin:10px 0; }
.warn { background:#FFF4E5; border-left:5px solid #FD9644; border-radius:10px; padding:12px 16px; font-size:.92rem; margin:10px 0; }
.result { background: linear-gradient(135deg,#00B894,#0984E3); color:#fff; border-radius:20px;
    padding:28px; text-align:center; box-shadow:0 10px 26px rgba(9,132,227,.3); }
.result .big { font-size:3.2rem; font-weight:800; line-height:1.1; }
.result .lbl { text-transform:uppercase; letter-spacing:1.2px; font-size:.8rem; opacity:.9; }
.badge { display:inline-block; background:#E8FFF6; color:#00875A; border-radius:20px; padding:3px 12px; font-size:.8rem; font-weight:700; }
.footer { text-align:center; color:#636E72; font-size:.82rem; margin-top:38px; }
div[data-testid="stTabs"] button { font-weight:600; }
.stButton > button, .stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button {
    border-radius: 12px; font-weight: 700; padding: 0.55rem 1.1rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Compatibility helpers (work on old and new Streamlit versions)
# --------------------------------------------------------------------------- #
def show_chart(fig, key: str) -> None:
    """Render a Plotly figure full-width."""
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_df(df: pd.DataFrame, **kwargs) -> None:
    """Render a DataFrame full-width."""
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kwargs)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kwargs)


def download(label: str, data, file_name: str, mime: str, key: str) -> None:
    """Download button that works on old and new Streamlit versions."""
    try:
        st.download_button(label, data, file_name, mime, key=key, width="stretch")
    except TypeError:
        st.download_button(label, data, file_name, mime, key=key,
                           use_container_width=True)


def kpi(label: str, value: str, sub: str = "", color: str = "#6C5CE7") -> str:
    """HTML for one KPI card."""
    return (f'<div class="kpi" style="border-top:4px solid {color}">'
            f'<div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
            f'<div class="kpi-sub">{sub}</div></div>')


def note(text: str, kind: str = "note") -> None:
    """Coloured info box."""
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


def section(title: str, subtitle: str = "") -> None:
    """Page heading with optional description."""
    st.markdown(f"## {title}")
    if subtitle:
        st.caption(subtitle)


# --------------------------------------------------------------------------- #
# Data / model availability
# --------------------------------------------------------------------------- #
def ensure_ready() -> None:
    """Make sure data + models exist; otherwise train automatically."""
    missing = missing_artifacts()
    stale = (not missing) and (not sklearn_version_matches())
    if not (missing or stale):
        return
    if st.session_state.get("train_failed"):
        st.error("Automatic setup failed earlier. Please run `python train.py` "
                 "in the project folder and refresh this page.")
        st.stop()
    reason = ("required files are missing" if missing else
              "the saved model was created with a different scikit-learn version")
    with st.spinner(f"Setting up the project ({reason}). Downloading data and "
                    "training four models - this takes about 30-60 seconds..."):
        try:
            from train import run_pipeline
            run_pipeline(verbose=False)
        except Exception as exc:
            st.session_state["train_failed"] = True
            st.error(f"Automatic setup failed: {exc}\n\nCheck your internet "
                     "connection, then run `python train.py` in the project folder.")
            st.stop()
    st.cache_data.clear()
    st.cache_resource.clear()
    st.rerun()


@st.cache_data(show_spinner=False)
def load_all() -> dict:
    """Load every table used by the dashboard (cached)."""
    clean = pd.read_csv(CLEAN_CSV)
    return {
        "raw": pd.read_csv(RAW_CSV),
        "clean": clean,
        "source": load_json(SOURCE_JSON),
        "cleaning": load_json(CLEANING_REPORT_JSON),
        "meta": load_metadata(),
        "results": load_comparison(),
        "preds": pd.read_csv(PREDICTIONS_CSV),
        "fi": pd.read_csv(IMPORTANCE_CSV),
        "insights": eda.compute_insights(clean),
    }


@st.cache_resource(show_spinner=False)
def get_model():
    """Load the saved best model once."""
    return load_best_model()


@st.cache_data(show_spinner=False)
def get_pdf_bytes(_token: str) -> bytes:
    """Build the PDF report (cached per training run)."""
    from report import build_pdf_report
    return build_pdf_report()


def to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def go_to(page: str) -> None:
    """Callback for navigation buttons."""
    st.session_state["nav"] = page


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_home(D: dict) -> None:
    df, meta, res = D["clean"], D["meta"], D["results"]
    best = res[res["Best"]].iloc[0]
    st.markdown(
        '<div class="hero"><span class="tag">OASIS INFOBYTE Data Science Internship - Task 3</span>'
        "<h1>Sales Prediction Using Machine Learning</h1>"
        "<p>An interactive data analytics and predictive modeling system for "
        "advertising-based sales forecasting - explore the data, compare four "
        "machine-learning models and predict sales from TV, Radio and Newspaper "
        "advertising budgets.</p></div>", unsafe_allow_html=True)

    c = st.columns(5)
    cards = [
        kpi("Records", f"{len(df)}", "markets in the data set", "#6C5CE7"),
        kpi("Features", "3", "TV, Radio, Newspaper", "#00B894"),
        kpi("Best model", best["Model"].replace(" Regressor", ""), "lowest test RMSE", "#0984E3"),
        kpi("Test R2", f"{best['R2']:.3f}", f"RMSE {best['RMSE']:.3f}", "#FD9644"),
        kpi("Average sales", f"{df[TARGET].mean():.2f}", SALES_UNIT, "#E84393"),
    ]
    for col, card in zip(c, cards):
        col.markdown(card, unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("### Project overview")
        st.write(
            "Companies spend on several advertising channels and need to know how "
            "that spending relates to sales. This project downloads the public "
            "*Advertising* data set, cleans it, explores it visually, trains four "
            "regression models on a reproducible train/test split and exposes the "
            "best one through an interactive prediction tool.")
        st.markdown("### Main objectives")
        st.markdown(
            "- Collect and clean a genuine public advertising data set\n"
            "- Explore how each advertising channel relates to sales\n"
            "- Train and fairly compare Linear Regression, Decision Tree, Random Forest "
            "and Gradient Boosting models\n"
            "- Select the best model from real test-set metrics\n"
            "- Provide an interactive, validated sales-prediction interface\n"
            "- Turn the results into data-driven business insights")
    with right:
        st.markdown("### Dataset summary")
        summary = df.describe().T[["mean", "min", "max"]].round(2)
        summary.insert(0, "Variable", summary.index)
        show_df(summary.reset_index(drop=True))
        note(f"Source: {D['source']['source_name']}. Train/test split: "
             f"{meta['train_rows']} / {meta['test_rows']} rows.")

    st.markdown("### Navigation guide")
    pages = [
        ("About Project", "Problem, method, tools and limits"),
        ("Dataset Explorer", "Browse, filter and download the data"),
        ("Sales Analysis", "Interactive charts and correlations"),
        ("Sales Prediction", "Enter budgets, get a prediction"),
        ("Model Comparison", "Metrics of all four models"),
        ("Business Insights", "Which channel matters most"),
    ]
    cols = st.columns(3)
    for i, (name, desc) in enumerate(pages):
        with cols[i % 3]:
            st.button(f"{name}  →", key=f"home_go_{name}", on_click=go_to,
                      args=(name,), help=desc)
            st.caption(desc)


def page_about(D: dict) -> None:
    meta = D["meta"]
    section("About the Project", "Context, approach and honest limitations")
    t1, t2, t3, t4, t5 = st.tabs(["Problem & Objectives", "Why it matters",
                                  "Solution & Methodology", "Tools", "Applications & Future"])
    with t1:
        st.markdown("#### Problem statement")
        st.write("Given the advertising budget spent on TV, Radio and Newspaper in a "
                 "market, estimate the resulting sales and understand which channels "
                 "are most strongly associated with sales.")
        st.markdown("#### Project objectives")
        st.markdown("1. Acquire and clean a real data set.\n2. Perform exploratory analysis.\n"
                    "3. Train four regression algorithms and compare them with MAE, MSE, RMSE and R2.\n"
                    "4. Deploy the best model in an interactive dashboard.\n"
                    "5. Derive actionable, data-based recommendations.")
    with t2:
        st.markdown("#### Why sales prediction is important")
        st.write("Accurate sales estimates support budget planning, inventory and "
                 "production decisions, and help compare the efficiency of marketing channels.")
        st.markdown("#### Existing challenges")
        st.markdown("- Marketing effects are noisy and depend on many unobserved factors.\n"
                    "- Spend across channels is usually correlated, which blurs individual effects.\n"
                    "- Real data sets are small or incomplete, so models can over-fit.\n"
                    "- Decision makers need explanations, not only numbers.")
    with t3:
        st.markdown("#### Proposed solution")
        st.write("An end-to-end, reproducible machine-learning system with an interactive "
                 "Streamlit front end.")
        st.markdown("#### Methodology")
        st.markdown(
            f"1. **Data collection** - automatic download of the Advertising data set.\n"
            f"2. **Cleaning** - numeric conversion, missing values, duplicates, invalid values, "
            f"IQR outlier analysis.\n"
            f"3. **Split** - {meta['train_rows']} training / {meta['test_rows']} test rows, "
            f"`random_state={meta['random_state']}`, same split for every model.\n"
            f"4. **Pipelines** - median imputation and (for Linear Regression) standard scaling "
            f"are fitted on training data only, which avoids data leakage.\n"
            f"5. **Tuning** - small grid search with {meta['cv_folds']}-fold cross-validation on the "
            f"training split for the three non-linear models.\n"
            f"6. **Evaluation** - MAE, MSE, RMSE and R2 on the untouched test set.\n"
            f"7. **Selection** - lowest test RMSE (ties broken by R2).")
    with t4:
        st.markdown("#### Tools and technologies")
        st.markdown("Python - Pandas - NumPy - Scikit-learn - Matplotlib - Seaborn - Plotly - "
                    "Streamlit - Joblib - ReportLab (PDF report)")
    with t5:
        a, b = st.columns(2)
        with a:
            st.markdown("#### Applications")
            st.markdown("- Marketing budget planning\n- Channel-mix comparison\n"
                        "- What-if scenario analysis\n- Teaching regression and model comparison")
            st.markdown("#### Limitations")
            st.markdown("- Only 200 rows and three features; test set has "
                        f"{meta['test_rows']} rows, so metrics have noticeable uncertainty.\n"
                        "- Correlation does not imply causation.\n"
                        "- Tree-based models cannot extrapolate beyond the budgets seen in training.\n"
                        "- No time, season, price or competitor information.")
        with b:
            st.markdown("#### Future scope")
            st.markdown("- Larger, time-stamped multi-market data\n- Additional features "
                        "(price, season, promotions)\n- Prediction intervals\n"
                        "- Model explainability with SHAP\n- Scheduled retraining and monitoring")
        note(CAUTION, "warn")


def page_dataset(D: dict) -> None:
    raw, df, cleaning = D["raw"], D["clean"], D["cleaning"]
    section("Dataset Explorer", "Inspect the original and the cleaned data")
    c = st.columns(4)
    c[0].markdown(kpi("Records", str(len(df)), "after cleaning"), unsafe_allow_html=True)
    c[1].markdown(kpi("Features", "3", "+ 1 target (Sales)", "#00B894"), unsafe_allow_html=True)
    c[2].markdown(kpi("Missing values", str(int(df.isna().sum().sum())), "cleaned data", "#FD9644"), unsafe_allow_html=True)
    c[3].markdown(kpi("Duplicates", str(int(df.duplicated().sum())), "cleaned data", "#E84393"), unsafe_allow_html=True)
    st.write("")
    note("<b>Units:</b> " + UNIT_NOTE)

    t1, t2, t3, t4 = st.tabs(["Preview", "Statistics", "Types & missing values", "Downloads"])
    with t1:
        which = st.radio("Show", ["Cleaned data", "Original file"], horizontal=True)
        data = df if which == "Cleaned data" else raw
        lo, hi = float(data[TARGET].min()), float(data[TARGET].max())
        rng = st.slider("Filter by Sales", lo, hi, (lo, hi))
        n = st.slider("Rows to display", 5, len(data), min(20, len(data)))
        view = data[(data[TARGET] >= rng[0]) & (data[TARGET] <= rng[1])]
        st.caption(f"{len(view)} of {len(data)} rows match the filter.")
        show_df(view.head(n))
    with t2:
        stats = df.describe().T.round(3)
        stats.insert(0, "Variable", stats.index)
        show_df(stats.reset_index(drop=True))
    with t3:
        a, b = st.columns(2)
        with a:
            st.markdown("**Data types**")
            show_df(pd.DataFrame({"Column": df.columns, "Type": [str(t) for t in df.dtypes]}))
        with b:
            st.markdown("**Missing-value report**")
            show_df(pd.DataFrame({
                "Column": list(cleaning["before"]["missing_values"].keys()),
                "Missing (original)": list(cleaning["before"]["missing_values"].values()),
                "Missing (cleaned)": [int(df[c].isna().sum()) for c in cleaning["before"]["missing_values"]],
            }))
        st.markdown("**Cleaning summary**")
        steps = []
        for s in cleaning["steps"]:
            detail = {k: v for k, v in s.items() if k not in ("step", "details", "decision", "strategy")}
            steps.append({"Step": s["step"], "Result": str(detail) if detail else "see outlier table"})
        show_df(pd.DataFrame(steps))
        out = cleaning["steps"][-1]["details"]
        show_df(pd.DataFrame([{"Column": k, "Outliers (1.5 x IQR)": v["outlier_count"],
                               "Values": str(v["outlier_values"])} for k, v in out.items()]))
        note(cleaning["steps"][-1]["decision"])
    with t4:
        a, b = st.columns(2)
        with a:
            download("Download cleaned dataset (CSV)", to_csv(df), "advertising_cleaned.csv",
                     "text/csv", "dl_clean")
        with b:
            download("Download original dataset (CSV)", RAW_CSV.read_bytes(), "advertising.csv",
                     "text/csv", "dl_raw")
        src = D["source"]
        st.markdown(f"**Source:** [{src['source_name']}]({src['source_url']})  \n"
                    f"**Reference:** {src['original_reference']}  \n"
                    f"**Downloaded:** {src['downloaded_at']}  |  **SHA-256:** `{src['sha256'][:16]}...`")


def page_analysis(D: dict) -> None:
    full = D["clean"]
    section("Sales Analysis", "Interactive exploration of advertising budgets and sales")
    lo, hi = float(full[TARGET].min()), float(full[TARGET].max())
    rng = st.slider("Filter markets by Sales (applies to all charts below)", lo, hi, (lo, hi))
    df = full[(full[TARGET] >= rng[0]) & (full[TARGET] <= rng[1])]
    if len(df) < 10:
        st.warning("Too few markets in this range for meaningful charts - widen the filter.")
        return
    st.caption(f"Showing {len(df)} of {len(full)} markets.")

    t1, t2, t3, t4, t5 = st.tabs(["Sales distribution", "Channel vs Sales", "Budget analysis",
                                  "Correlation", "Insights"])
    with t1:
        show_chart(eda.fig_sales_distribution(df), "an_dist")
        c = st.columns(3)
        c[0].metric("Mean sales", f"{df[TARGET].mean():.2f}")
        c[1].metric("Median sales", f"{df[TARGET].median():.2f}")
        c[2].metric("Std deviation", f"{df[TARGET].std():.2f}")
    with t2:
        feat = st.selectbox("Advertising channel", FEATURES)
        show_chart(eda.fig_feature_scatter(df, feat), f"an_sc_{feat}")
        show_chart(eda.fig_all_scatters(df), "an_all")
    with t3:
        show_chart(eda.fig_budget_comparison(df), "an_budget")
        show_chart(eda.fig_budget_levels(df), "an_levels")
    with t4:
        show_chart(eda.fig_correlation(df), "an_corr")
        if st.checkbox("Show pair plot (scatter matrix)"):
            show_chart(eda.fig_pairplot(df), "an_pair")
    with t5:
        corr = df[FEATURES + [TARGET]].corr()[TARGET].drop(TARGET).sort_values(ascending=False)
        top = corr.index[0]
        lines = [f"- **{f}**: correlation with Sales r = {v:.3f}" for f, v in corr.items()]
        st.markdown("\n".join(lines))
        note(f"In the selected markets, <b>{top}</b> has the strongest positive correlation with "
             "Sales. Correlation shows association only, not causation. See the Business "
             "Insights page for the full-data analysis.")


def page_prediction(D: dict) -> None:
    df, meta, res = D["clean"], D["meta"], D["results"]
    model = get_model()
    best = meta["best_model"]
    rngs = meta["data_ranges"]
    section("Sales Prediction", "Enter advertising budgets and predict sales with the trained best model")
    note(f"<b>Units:</b> budgets are in the data set's <i>{BUDGET_UNIT}</i> and sales in <i>{SALES_UNIT}</i>. "
         "The original file defines no currency, so none is shown. " + CAUTION)

    if "history" not in st.session_state:
        st.session_state["history"] = []

    tab_single, tab_batch = st.tabs(["Single prediction", "Batch prediction (CSV)"])
    with tab_single:
        left, right = st.columns([1, 1.25], gap="large")
        with left:
            st.markdown("#### Advertising budgets")
            with st.form("predict_form"):
                tv = st.number_input(f"TV budget ({BUDGET_UNIT})", min_value=0.0, max_value=1000.0,
                                     value=round(rngs["TV"]["median"], 1), step=1.0, format="%.1f",
                                     help=f"Observed range: {rngs['TV']['min']:.1f} - {rngs['TV']['max']:.1f}")
                radio = st.number_input(f"Radio budget ({BUDGET_UNIT})", min_value=0.0, max_value=1000.0,
                                        value=round(rngs["Radio"]["median"], 1), step=1.0, format="%.1f",
                                        help=f"Observed range: {rngs['Radio']['min']:.1f} - {rngs['Radio']['max']:.1f}")
                news = st.number_input(f"Newspaper budget ({BUDGET_UNIT})", min_value=0.0, max_value=1000.0,
                                       value=round(rngs["Newspaper"]["median"], 1), step=1.0, format="%.1f",
                                       help=f"Observed range: {rngs['Newspaper']['min']:.1f} - {rngs['Newspaper']['max']:.1f}")
                submitted = st.form_submit_button("🔮 Predict sales", type="primary")
            st.caption("Defaults are the median budgets of the data set. "
                       "Each prediction is added to the history below.")

            if submitted:
                vals = {"TV": tv, "Radio": radio, "Newspaper": news}
                try:
                    validate_inputs(tv, radio, news)
                    too_big = [f for f, v in vals.items() if v > 3 * rngs[f]["max"]]
                    if too_big:
                        raise ValueError("Value for " + ", ".join(too_big) + " is more than 3x the "
                                         "largest budget in the data set; the model cannot give a "
                                         "meaningful estimate there.")
                    with st.spinner("Predicting..."):
                        pred = predict_sales(model, tv, radio, news)
                    outside = [f for f, v in vals.items() if not rngs[f]["min"] <= v <= rngs[f]["max"]]
                    st.session_state["last"] = {"inputs": vals, "pred": pred, "outside": outside}
                    st.session_state["history"].append({
                        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "TV": tv, "Radio": radio, "Newspaper": news,
                        "Predicted_Sales": round(pred, 3), "Model": best})
                except Exception as exc:
                    st.session_state.pop("last", None)
                    st.error(f"Could not make a prediction: {exc}")

        with right:
            last = st.session_state.get("last")
            if not last:
                st.markdown("#### Result")
                st.info("Enter budgets and press **Predict sales** to see the estimate here.")
            else:
                pred, vals = last["pred"], last["inputs"]
                st.markdown(f'<div class="result"><div class="lbl">Estimated sales</div>'
                            f'<div class="big">{pred:.2f}</div><div class="lbl">{SALES_UNIT} - '
                            f'model: {best}</div></div>', unsafe_allow_html=True)
                if last["outside"]:
                    note("Input outside the range seen in training for: <b>" + ", ".join(last["outside"]) +
                         "</b>. The estimate is an extrapolation and less reliable (tree-based models "
                         "stay flat beyond the training range).", "warn")
                mean_s = df[TARGET].mean()
                pct = float((df[TARGET] < pred).mean() * 100)
                best_row = res[res["Best"]].iloc[0]
                direction = "above" if pred >= mean_s else "below"
                st.markdown("#### Input summary")
                show_df(pd.DataFrame({"Channel": FEATURES, f"Budget ({BUDGET_UNIT})": [vals[f] for f in FEATURES]}))
                fig, deltas = eda.fig_whatif(model, vals["TV"], vals["Radio"], vals["Newspaper"])
                top = max(deltas, key=lambda k: abs(deltas[k]))
                st.markdown("#### Explanation")
                st.markdown(
                    f"- The **{best}** model, trained on {meta['train_rows']} real markets, estimates "
                    f"**{pred:.2f} {SALES_UNIT}** for these budgets.\n"
                    f"- That is **{abs(pred - mean_s):.2f} {direction}** the data-set average of {mean_s:.2f} "
                    f"and higher than about **{pct:.0f}%** of the observed markets.\n"
                    f"- On unseen test markets this model's typical absolute error was "
                    f"**{best_row['MAE']:.2f}** (RMSE {best_row['RMSE']:.2f}); use this as a rough guide, "
                    f"not a guarantee.\n"
                    f"- Raising each budget by 10 {BUDGET_UNIT} (others fixed), the model's estimate "
                    f"changes most for **{top}** ({deltas[top]:+.3f}) - see the chart.")
                show_chart(fig, "pred_whatif")

        st.markdown("---")
        st.markdown("#### Prediction history")
        hist = st.session_state["history"]
        if hist:
            hdf = pd.DataFrame(hist)
            show_df(hdf)
            a, b = st.columns(2)
            with a:
                download("Download prediction history (CSV)", to_csv(hdf),
                         "prediction_history.csv", "text/csv", "dl_hist")
            with b:
                if st.button("Clear history", key="clear_hist"):
                    st.session_state["history"] = []
                    st.session_state.pop("last", None)
                    st.rerun()
        else:
            st.caption("No predictions yet.")

    with tab_batch:
        st.write(f"Upload a CSV with the columns **{', '.join(FEATURES)}** to predict many rows at once.")
        template = df[FEATURES].head(3)
        download("Download CSV template (3 real rows)", to_csv(template), "batch_template.csv",
                 "text/csv", "dl_template")
        up = st.file_uploader("Upload CSV", type=["csv"])
        if up is not None:
            try:
                out = predict_dataframe(model, pd.read_csv(up))
                out["Predicted_Sales"] = out["Predicted_Sales"].round(3)
                st.success(f"Predicted {len(out)} rows with {best}.")
                show_df(out)
                download("Download predictions (CSV)", to_csv(out), "batch_predictions.csv",
                         "text/csv", "dl_batch")
            except Exception as exc:
                st.error(f"Could not process the file: {exc}")


def page_models(D: dict) -> None:
    res, meta, preds, fi = D["results"], D["meta"], D["preds"], D["fi"]
    best = res[res["Best"]].iloc[0]
    section("Model Comparison", f"Four algorithms evaluated on the same {meta['test_rows']}-row test set")

    c = st.columns(4)
    c[0].markdown(kpi("Best model", best["Model"].replace(" Regressor", ""), "🏆 selected", "#00B894"), unsafe_allow_html=True)
    c[1].markdown(kpi("RMSE", f"{best['RMSE']:.4f}", "lower is better", "#6C5CE7"), unsafe_allow_html=True)
    c[2].markdown(kpi("MAE", f"{best['MAE']:.4f}", "lower is better", "#0984E3"), unsafe_allow_html=True)
    c[3].markdown(kpi("R2", f"{best['R2']:.4f}", "higher is better", "#FD9644"), unsafe_allow_html=True)
    st.write("")

    table = res[["Rank", "Model", "MAE", "MSE", "RMSE", "R2", "CV_RMSE_train", "Train_R2"]].copy()
    table.insert(2, "Selected", ["★ Best" if b else "" for b in res["Best"]])
    st.markdown("#### Metrics table")
    show_df(table.round(4))
    st.caption("CV_RMSE_train = 5-fold cross-validated RMSE on the training split. "
               "Train_R2 near 1.0 together with a lower test R2 indicates some over-fitting.")

    show_chart(eda.fig_model_metrics(res), "mc_metrics")

    t1, t2, t3 = st.tabs(["Actual vs Predicted", "Residual analysis", "Feature importance"])
    with t1:
        m = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(best["Model"]), key="avp_model")
        show_chart(eda.fig_actual_vs_predicted(preds, m), "mc_avp")
    with t2:
        m = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(best["Model"]), key="res_model")
        show_chart(eda.fig_residuals(preds, m), "mc_res")
    with t3:
        m = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(best["Model"]), key="fi_model")
        if m in TREE_MODELS:
            show_chart(eda.fig_feature_importance(fi, m, "impurity"), "mc_fi_imp")
        else:
            st.info("Linear Regression has no tree-based importance; showing permutation "
                    "importance below.")
        show_chart(eda.fig_feature_importance(fi, m, "permutation"), "mc_fi_perm")

    st.markdown("#### Why was this model selected?")
    cv_best = res.sort_values("CV_RMSE_train").iloc[0]["Model"]
    second = res.iloc[1]
    agree = ("The cross-validation ranking on the training data agrees." if cv_best == best["Model"]
             else f"Note: cross-validation on the training data ranked **{cv_best}** first, "
                  "so the ranking is not unanimous.")
    st.markdown(
        f"- **{best['Model']}** achieved the lowest test RMSE (**{best['RMSE']:.4f}**), the highest R2 "
        f"(**{best['R2']:.4f}**) and a MAE of {best['MAE']:.4f}.\n"
        f"- The runner-up, {second['Model']}, had RMSE {second['RMSE']:.4f} and R2 {second['R2']:.4f}.\n"
        f"- {agree}\n"
        f"- RMSE was the primary criterion because it penalises large errors; ties would be broken by R2.\n"
        f"- With only {meta['test_rows']} test rows, small differences between models can change with a "
        f"different split, so treat close rankings with caution.")

    st.markdown("#### Downloads")
    a, b, c2 = st.columns(3)
    with a:
        download("Model comparison report (CSV)", COMPARISON_CSV.read_bytes(),
                 "model_comparison.csv", "text/csv", "dl_cmp")
    with b:
        download("Test-set predictions (CSV)", PREDICTIONS_CSV.read_bytes(),
                 "test_predictions.csv", "text/csv", "dl_preds")
    with c2:
        try:
            pdf = get_pdf_bytes(meta["trained_at"])
            download("Project report (PDF)", pdf, "sales_prediction_report.pdf",
                     "application/pdf", "dl_pdf")
        except Exception as exc:
            st.error(f"PDF report could not be generated: {exc}")


def page_insights(D: dict) -> None:
    ins, df, res = D["insights"], D["clean"], D["results"]
    section("Business Insights", "Everything below is computed from the data - nothing is hard-coded")
    corr, std = ins["correlation_with_sales"], ins["standardized_coefficients"]
    strongest = ins["strongest_channel"]

    c = st.columns(3)
    for col, f in zip(c, FEATURES):
        col.markdown(kpi(f"{f} correlation", f"{corr[f]:.3f}",
                         "strongest" if f == strongest else "with Sales", FEATURE_COLORS[f]),
                     unsafe_allow_html=True)
    st.write("")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Strongest channel")
        st.write(f"**{strongest}** has the strongest linear relationship with sales "
                 f"(r = {corr[strongest]:.3f}; it alone explains about {corr[strongest] ** 2 * 100:.0f}% "
                 f"of the variance in sales in this data set).")
        coef = pd.DataFrame({"Channel": FEATURES,
                             "Correlation r": [corr[f] for f in FEATURES],
                             "Std. coefficient": [std[f] for f in FEATURES],
                             "Sales change per +1 budget unit*": [ins["raw_coefficients"][f] for f in FEATURES]})
        show_df(coef.round(4))
        st.caption("*Multiple linear regression on the full data (descriptive, all three channels together).")
    with right:
        show_chart(eda.fig_correlation(df), "bi_corr")

    st.markdown("#### Relationship between advertising and sales")
    lines = []
    for f in FEATURES:
        if abs(std[f]) < 0.1:
            lines.append(f"- **{f}**: once the other channels are accounted for, the association is "
                         f"very weak (standardised coefficient {std[f]:.3f}) although its simple correlation "
                         f"with sales is {corr[f]:.3f}. This suggests {f}'s apparent link may come from "
                         f"its correlation with other channels.")
        else:
            lines.append(f"- **{f}**: positive association - on average sales rise by about "
                         f"{ins['raw_coefficients'][f]:.3f} {SALES_UNIT} per extra budget unit when the other "
                         f"channels are held constant (standardised coefficient {std[f]:.3f}).")
    st.markdown("\n".join(lines))
    gain = ins["cv_r2_with_tv_radio_interaction"] - ins["cv_r2_additive"]
    if gain > 0.01:
        st.markdown(f"- **Combined spend**: adding a TV x Radio interaction term raises cross-validated R2 "
                    f"from {ins['cv_r2_additive']:.3f} to {ins['cv_r2_with_tv_radio_interaction']:.3f}, "
                    f"which suggests the channels may work better together than a simple additive model "
                    f"assumes. This also helps explain why non-linear models fit better than Linear Regression.")
    show_chart(eda.fig_budget_levels(df), "bi_levels")

    st.markdown("#### Data-driven recommendations")
    weakest_std = min(FEATURES, key=lambda k: abs(std[k]))
    recs = [
        f"Prioritise **{strongest}** when testing budget increases: it shows the strongest relationship with sales.",
        f"Examine the return on **{weakest_std}** spending: its association with sales is the weakest once other channels are included.",
        f"Test combinations of channels rather than each in isolation"
        + (", since the interaction analysis points to a joint effect." if gain > 0.01 else "."),
        "Validate these findings with controlled experiments (e.g. A/B tests across markets) before large budget changes.",
        "Collect more data (more markets, time periods, price and promotions) to improve reliability.",
    ]
    st.markdown("\n".join(f"{i}. {r}" for i, r in enumerate(recs, 1)))
    note("<b>Correlation does not necessarily imply causation.</b> These insights describe "
         "patterns in 200 markets; unobserved factors (price, season, competition) may influence both "
         "advertising and sales. " + CAUTION, "warn")


# --------------------------------------------------------------------------- #
# Navigation
# --------------------------------------------------------------------------- #
PAGES = {
    "Home": page_home, "About Project": page_about, "Dataset Explorer": page_dataset,
    "Sales Analysis": page_analysis, "Sales Prediction": page_prediction,
    "Model Comparison": page_models, "Business Insights": page_insights,
}
ICONS = {"Home": "🏠", "About Project": "ℹ️", "Dataset Explorer": "🗂️", "Sales Analysis": "📊",
         "Sales Prediction": "🔮", "Model Comparison": "🏆", "Business Insights": "💡"}


def main() -> None:
    ensure_ready()
    if "nav" not in st.session_state:
        st.session_state["nav"] = "Home"
    with st.sidebar:
        st.markdown('<div class="brand">📈 Sales Predictor<small>Advertising analytics &amp; ML dashboard</small></div>',
                    unsafe_allow_html=True)
        st.markdown("---")
        st.radio("Navigation", list(PAGES.keys()), key="nav", label_visibility="collapsed",
                 format_func=lambda p: f"{ICONS[p]}  {p}")
        st.markdown("---")
        try:
            D = load_all()
            get_model()
            st.markdown("**System status**")
            st.markdown(f"✅ Dataset loaded ({len(D['clean'])} rows)  \n"
                        f"✅ Model loaded: {D['meta']['best_model']}")
        except Exception as exc:
            st.error(f"Could not load data or model: {exc}")
            st.stop()
        st.markdown("---")
        st.caption("Author: Ankita Gupta  \nOASIS INFOBYTE Data Science Internship")
    try:
        PAGES[st.session_state["nav"]](D)
    except Exception as exc:
        st.error(f"Something went wrong while showing this page: {exc}")
        st.exception(exc)
    st.markdown('<div class="footer">Sales Prediction Using Machine Learning - Ankita Gupta - '
                'OASIS INFOBYTE Data Science Internship</div>', unsafe_allow_html=True)


main()
