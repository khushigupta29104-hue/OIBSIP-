"""
app.py
------
Iris Flower Classification - An Interactive Machine Learning-Based
Flower Species Prediction System.

Run with:   streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data_loader
import eda
import model as ml
from utils import (
    ACCENT,
    BEST_MODEL_PATH,
    COMPARISON_PATH,
    FEATURES,
    PRIMARY,
    SPECIES,
    SPECIES_COLORS,
    SPECIES_EMOJI,
    SPECIES_INFO,
    TARGET,
    load_artifact,
)

st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# Styling
# ============================================================================
CSS = f"""
<style>
.block-container {{padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px;}}
h1, h2, h3 {{color: #2D2A4A; font-weight: 700;}}
.hero {{
    background: linear-gradient(135deg, {PRIMARY} 0%, {ACCENT} 60%, #2ECC71 100%);
    padding: 2.2rem 2.4rem; border-radius: 22px; margin-bottom: 1.4rem;
    box-shadow: 0 10px 30px rgba(108, 92, 231, .25);
}}
.hero h1, .hero p, .hero span {{color: white !important; margin: 0;}}
.hero h1 {{font-size: 2.5rem; line-height: 1.2;}}
.hero p {{font-size: 1.1rem; opacity: .95; margin-top: .5rem;}}
.badge {{display:inline-block; background: rgba(255,255,255,.22); padding: .25rem .8rem;
        border-radius: 999px; font-size: .85rem; margin: .8rem .4rem 0 0; color:white;}}
.metric-card {{
    background: white; border-radius: 16px; padding: 1.1rem 1.3rem;
    box-shadow: 0 4px 16px rgba(108, 92, 231, .12); border-left: 6px solid var(--c);
    margin-bottom: .8rem; height: 100%;
}}
.metric-card .label {{font-size: .82rem; color: #6B6B8D; text-transform: uppercase; letter-spacing: .06em;}}
.metric-card .value {{font-size: 1.9rem; font-weight: 800; color: #2D2A4A; line-height: 1.2;}}
.metric-card .sub {{font-size: .8rem; color: #8A8AA8;}}
.card {{
    background: white; border-radius: 16px; padding: 1.2rem 1.4rem; margin-bottom: 1rem;
    box-shadow: 0 4px 16px rgba(45, 42, 74, .08); border-top: 5px solid var(--c); height: 100%;
}}
.card h4 {{margin: 0 0 .5rem 0; color: #2D2A4A; font-size: 1.08rem;}}
.card p, .card li {{color: #4A4766; font-size: .95rem; line-height: 1.6;}}
.card ul {{margin: .2rem 0 0 0; padding-left: 1.2rem;}}
.section-title {{
    display:flex; align-items:center; gap:.7rem; margin: 1.8rem 0 .8rem 0;
    font-size: 1.35rem; font-weight: 700; color: #2D2A4A;
}}
.section-title .num {{
    background: {PRIMARY}; color: white; border-radius: 10px; min-width: 2.2rem; height: 2.2rem;
    display:flex; align-items:center; justify-content:center; font-size: 1rem;
}}
.steps {{display:flex; flex-wrap:wrap; gap:.7rem; margin-bottom: .6rem;}}
.step {{
    flex: 1 1 140px; background: white; border-radius: 14px; padding: .9rem 1rem; text-align:center;
    box-shadow: 0 3px 12px rgba(45,42,74,.08); border-bottom: 4px solid {PRIMARY};
}}
.step .n {{font-weight: 800; color: {PRIMARY}; font-size: 1.2rem;}}
.step .t {{font-weight: 700; color: #2D2A4A; font-size: .95rem;}}
.step .d {{font-size: .8rem; color: #6B6B8D;}}
.result-card {{
    border-radius: 22px; padding: 1.8rem; text-align: center; color: white;
    box-shadow: 0 10px 28px rgba(0,0,0,.18);
}}
.result-card .emoji {{font-size: 3.5rem;}}
.result-card .name {{font-size: 2.4rem; font-weight: 800; margin: .2rem 0;}}
.result-card .conf {{font-size: 1.1rem; opacity: .95;}}
.best-banner {{
    background: linear-gradient(90deg, #FFF3C4, #FFE08A); border-radius: 16px; padding: 1rem 1.4rem;
    border-left: 6px solid #F5B700; color: #5B4500; margin-bottom: 1rem;
}}
.best-banner b {{color: #3D2F00;}}
[data-testid="stSidebar"] {{border-right: 1px solid #DDD9FF;}}
.sidebar-brand {{text-align:center; padding: .5rem 0 1rem 0;}}
.sidebar-brand .logo {{font-size: 2.6rem;}}
.sidebar-brand .t {{font-weight: 800; color: {PRIMARY}; font-size: 1.15rem;}}
.sidebar-brand .s {{font-size: .78rem; color: #6B6B8D;}}
.footer {{text-align:center; color:#8A8AA8; font-size:.85rem; margin-top:2.5rem;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ============================================================================
# Small UI helpers
# ============================================================================
def show_plot(fig, key=None):
    """Display a Plotly figure (works on old and new Streamlit versions)."""
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_df(data, **kwargs):
    """Display a DataFrame (works on old and new Streamlit versions)."""
    try:
        st.dataframe(data, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(data, use_container_width=True, **kwargs)


def metric_card(label, value, color=PRIMARY, sub="", tooltip=""):
    return (
        f'<div class="metric-card" style="--c:{color}" title="{tooltip}">'
        f'<div class="label">{label}</div><div class="value">{value}</div>'
        f'<div class="sub">{sub}</div></div>'
    )


def card(title, body, color=PRIMARY):
    return f'<div class="card" style="--c:{color}"><h4>{title}</h4>{body}</div>'


def section_title(num, title):
    st.markdown(
        f'<div class="section-title"><div class="num">{num}</div>{title}</div>',
        unsafe_allow_html=True,
    )


def bullets(items):
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def hero(title, subtitle, badges=()):
    chips = "".join(f'<span class="badge">{b}</span>' for b in badges)
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p>{chips}</div>',
        unsafe_allow_html=True,
    )


def pct(x):
    return f"{x * 100:.2f}%"


# ============================================================================
# Cached loaders
# ============================================================================
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    return data_loader.get_dataset()


@st.cache_resource(show_spinner="Loading trained models ...")
def load_models():
    """Load saved models. If they do not exist yet, train them automatically."""
    df = data_loader.get_dataset()
    if not (BEST_MODEL_PATH.exists() and COMPARISON_PATH.exists()):
        ml.train_pipeline(df)
    return load_artifact(BEST_MODEL_PATH), load_artifact(COMPARISON_PATH)


@st.cache_resource(show_spinner="Rendering Seaborn chart ...")
def cached_sns(kind: str):
    funcs = {
        "pairplot": eda.sns_pairplot,
        "boxplots": eda.sns_boxplots,
        "heatmap": eda.sns_heatmap,
        "distributions": eda.sns_distributions,
    }
    return funcs[kind](load_data())


# ============================================================================
# Page A - Home
# ============================================================================
def page_home(df, best, comp):
    ov = eda.dataset_overview(df)
    hero(
        "🌸 Iris Flower Classification",
        "An Interactive Machine Learning-Based Flower Species Prediction System",
        ["Python", "Scikit-learn", "Streamlit", "Plotly", "Oasis Infobyte Internship"],
    )
    st.markdown(
        "Measure a flower's **sepals** and **petals**, and this system tells you which of three "
        "iris species it belongs to - powered by machine-learning models trained on the classic "
        "Iris dataset. Explore the data, compare four algorithms and try live predictions."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(metric_card("Total Records", ov["rows"], PRIMARY, "flower observations",
                            "Number of rows in the dataset"), unsafe_allow_html=True)
    c2.markdown(metric_card("Species", ov["species"], "#FF6B9D", "Setosa · Versicolor · Virginica",
                            "Number of target classes"), unsafe_allow_html=True)
    c3.markdown(metric_card("Features", ov["features"], ACCENT, "sepal & petal measurements",
                            "Number of input measurements"), unsafe_allow_html=True)
    best_acc = comp["metrics"].iloc[0]["Accuracy"]
    c4.markdown(metric_card("Best Test Accuracy", pct(best_acc), "#2ECC71", comp["best_model_name"],
                            "Accuracy of the best model on the held-out test set"),
                unsafe_allow_html=True)

    st.markdown("### 📊 Dataset Overview")
    left, right = st.columns([3, 2])
    with left:
        st.caption("First rows of the dataset (loaded automatically from scikit-learn)")
        show_df(df.head(8), hide_index=True)
        st.markdown(
            f"**Data quality:** {ov['missing']} missing values · {ov['duplicates']} duplicate "
            f"row(s) · {ov['columns']} columns."
        )
    with right:
        show_plot(eda.fig_species_distribution(df), key="home_pie")

    st.markdown("### 🎨 Visual Summary")
    a, b = st.columns([3, 2])
    with a:
        show_plot(eda.fig_sepal_vs_petal(df), key="home_sp")
    with b:
        show_plot(eda.fig_radar(df), key="home_radar")

    st.markdown("### 🧭 How to use this dashboard")
    cols = st.columns(3)
    guide = [
        ("📘 Learn", "Open <b>About Project</b> for the full explanation, then <b>Dataset Explorer</b> "
                     "and <b>Exploratory Data Analysis</b> to understand the data.", PRIMARY),
        ("🤖 Compare", "Open <b>Model Performance</b> to see how Logistic Regression, KNN, Decision "
                       "Tree and Random Forest performed on unseen data.", ACCENT),
        ("🔮 Predict", "Open <b>Flower Prediction</b>, enter measurements and get an instant "
                       "species prediction with probabilities.", "#FF6B9D"),
    ]
    for col, (t, d, c) in zip(cols, guide):
        col.markdown(card(t, f"<p>{d}</p>", c), unsafe_allow_html=True)


# ============================================================================
# Page B - About Project
# ============================================================================
def page_about(df, best, comp):
    ov = eda.dataset_overview(df)
    hero(
        "ℹ️ About the Project",
        "Everything you need to understand this project - in simple language.",
        ["Classification", "Supervised Learning", "Beginner Friendly"],
    )

    # 1 ---------------------------------------------------------------
    section_title(1, "Project Title")
    st.markdown(
        card("Iris Flower Classification",
             "<p><b>An Interactive Machine Learning-Based Flower Species Prediction System</b><br>"
             "Developed as part of the Oasis Infobyte Data Science Internship.</p>", PRIMARY),
        unsafe_allow_html=True,
    )

    # 2 & 3 -----------------------------------------------------------
    c1, c2 = st.columns(2)
    with c1:
        section_title(2, "Project Overview")
        st.markdown(card(
            "What is this project?",
            "<p>This project uses <b>machine learning</b> to recognise the species of an iris flower "
            "from just four measurements. Several algorithms are trained on real botanical data, "
            "compared fairly on unseen samples, and the best one powers an interactive prediction "
            "tool inside this web dashboard.</p>", ACCENT), unsafe_allow_html=True)
    with c2:
        section_title(3, "Problem Statement")
        st.markdown(card(
            "The problem",
            "<p>Iris flowers of different species look very similar to the untrained eye. Identifying "
            "a species by hand needs expertise and is slow and error-prone.</p>"
            "<p><b>Question:</b> given the sepal length, sepal width, petal length and petal width of "
            "a flower, can a computer reliably predict whether it is <i>Setosa</i>, <i>Versicolor</i> "
            "or <i>Virginica</i>?</p>", "#FF6B9D"), unsafe_allow_html=True)

    # 4 ---------------------------------------------------------------
    section_title(4, "Project Objective")
    objectives = [
        "Understand and explore the Iris flower dataset.",
        "Analyse relationships between flower measurements.",
        "Identify the most important features for telling species apart.",
        "Develop machine-learning classification models.",
        "Compare the models using accuracy, precision, recall, F1-score and confusion matrices.",
        "Predict the species from user-provided measurements.",
        "Present predictions and model performance through an interactive dashboard.",
    ]
    cols = st.columns(2)
    half = (len(objectives) + 1) // 2
    cols[0].markdown(card("Goals (1-4)", bullets(objectives[:half]), "#2ECC71"), unsafe_allow_html=True)
    cols[1].markdown(card("Goals (5-7)", bullets(objectives[half:]), "#2ECC71"), unsafe_allow_html=True)

    # 5 ---------------------------------------------------------------
    section_title(5, "Dataset Description")
    d1, d2 = st.columns([3, 2])
    with d1:
        feat_info = pd.DataFrame(
            {
                "Feature": FEATURES + [TARGET],
                "Meaning": [
                    "Length of the sepal (the outer green leaf-like part of the flower)",
                    "Width of the sepal",
                    "Length of the petal (the coloured part of the flower)",
                    "Width of the petal",
                    "Target: Setosa, Versicolor or Virginica",
                ],
                "Type": ["Numeric (cm)"] * 4 + ["Category"],
            }
        )
        show_df(feat_info, hide_index=True)
    with d2:
        st.markdown(card(
            "Dataset facts",
            bullets([
                f"<b>{ov['rows']}</b> observations, <b>{ov['features']}</b> input features.",
                f"<b>{ov['species']}</b> species with equal samples in each class.",
                "Source: the official Iris dataset bundled with scikit-learn "
                "(<code>sklearn.datasets.load_iris()</code>).",
                "Loaded automatically - no manual download needed. A local copy is stored in "
                "<code>dataset/iris.csv</code>.",
            ]), PRIMARY), unsafe_allow_html=True)

    # 6 ---------------------------------------------------------------
    section_title(6, "Tools and Technologies Used")
    tools = pd.DataFrame(
        {
            "Technology": ["Python", "Pandas", "NumPy", "Scikit-learn", "Matplotlib", "Seaborn",
                           "Plotly", "Streamlit", "Joblib"],
            "Purpose": [
                "Main programming language",
                "Dataset handling and analysis",
                "Numerical computations",
                "Machine-learning algorithms, preprocessing and evaluation",
                "Statistical visualisations",
                "Exploratory data analysis visualisations",
                "Interactive dashboard charts",
                "Web dashboard development",
                "Saving and loading trained models",
            ],
        }
    )
    show_df(tools, hide_index=True)

    # 7 ---------------------------------------------------------------
    section_title(7, "Machine Learning Algorithms")
    algos = [
        ("Logistic Regression", "A linear model that estimates the probability of each species. Simple, fast "
         "and easy to interpret. Uses scaled features.", PRIMARY),
        ("K-Nearest Neighbors", "Classifies a flower by looking at the 5 most similar flowers in the training "
         "data and taking a majority vote. Uses scaled features.", ACCENT),
        ("Decision Tree", "Learns a flowchart of yes/no questions on the measurements (e.g. "
         "'is petal length below 2.5 cm?'). Very easy to explain.", "#FF6B9D"),
        ("Random Forest", "Combines many decision trees and averages their votes, giving more stable "
         "and robust predictions.", "#2ECC71"),
    ]
    cols = st.columns(2)
    for i, (n, d, c) in enumerate(algos):
        cols[i % 2].markdown(card(n, f"<p>{d}</p>", c), unsafe_allow_html=True)

    # 8 ---------------------------------------------------------------
    section_title(8, "Project Methodology / Workflow")
    steps = [
        ("Load", "Iris data loaded from scikit-learn and saved as CSV"),
        ("Explore", "Shape, types, missing values, duplicates, statistics"),
        ("Visualise", "Distributions, boxplots, correlations, pair plots"),
        ("Split", "80% training / 20% testing, stratified, fixed random_state"),
        ("Train", "Four models trained (scaling inside a pipeline - no data leakage)"),
        ("Evaluate", "Accuracy, precision, recall, F1, confusion matrix"),
        ("Deploy", "Best model saved with Joblib and used in this dashboard"),
    ]
    html = '<div class="steps">' + "".join(
        f'<div class="step"><div class="n">{i}</div><div class="t">{t}</div><div class="d">{d}</div></div>'
        for i, (t, d) in enumerate(steps, 1)
    ) + "</div>"
    st.markdown(html, unsafe_allow_html=True)

    # 9 & 10 ----------------------------------------------------------
    c1, c2 = st.columns(2)
    with c1:
        section_title(9, "Expected Output")
        st.markdown(card("What you get", bullets([
            "Insightful exploratory analysis of the Iris data.",
            "Four trained classifiers with real evaluation results.",
            "A clearly identified best-performing model.",
            "A live tool that predicts the species of any flower from its measurements, with "
            "probabilities for all three species.",
        ]), ACCENT), unsafe_allow_html=True)
    with c2:
        section_title(10, "Real-World Applications")
        st.markdown(card("Where this idea is used", bullets([
            "Botany and biodiversity research - automatic plant identification.",
            "Agriculture - classifying crop varieties and detecting plant types.",
            "Education - a hands-on introduction to machine learning.",
            "Mobile plant-identification apps and garden-management tools.",
            "The same method applies to any problem that classifies objects from measurements "
            "(medical diagnosis, quality control, etc.).",
        ]), "#FF6B9D"), unsafe_allow_html=True)

    # 11 & 12 ---------------------------------------------------------
    c1, c2 = st.columns(2)
    with c1:
        section_title(11, "Project Limitations")
        st.markdown(card("Things to keep in mind", bullets([
            f"Small dataset ({ov['rows']} samples) - results may not generalise to larger real-world data.",
            f"The test set has only {comp['split']['test_size']} flowers, so one extra mistake changes "
            "accuracy by about 3 percentage points; close model scores are not strong evidence.",
            "Only four numeric measurements are used - no images, colour or habitat information.",
            "Only three species are supported; other iris species will be forced into one of them.",
            "Iris classes are unusually well separated, so real-world problems are usually harder.",
        ]), "#F5B700"), unsafe_allow_html=True)
    with c2:
        section_title(12, "Future Scope")
        st.markdown(card("Where it can grow", bullets([
            "Hyper-parameter tuning with GridSearchCV / RandomizedSearchCV.",
            "More algorithms such as SVM, Gradient Boosting and Neural Networks.",
            "Image-based flower recognition with deep learning (CNNs).",
            "Model explainability with SHAP or LIME.",
            "Deployment to the cloud (Streamlit Community Cloud, Docker) and a mobile-friendly app.",
            "Support for larger, more diverse flower datasets.",
        ]), "#2ECC71"), unsafe_allow_html=True)


# ============================================================================
# Page C - Dataset Explorer
# ============================================================================
def page_explorer(df, best, comp):
    hero("🗂️ Dataset Explorer", "Browse, filter and inspect the Iris dataset.")
    ov = eda.dataset_overview(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(metric_card("Rows", ov["rows"], PRIMARY), unsafe_allow_html=True)
    c2.markdown(metric_card("Columns", ov["columns"], ACCENT), unsafe_allow_html=True)
    c3.markdown(metric_card("Missing Values", ov["missing"], "#2ECC71"), unsafe_allow_html=True)
    c4.markdown(metric_card("Duplicate Rows", ov["duplicates"], "#FF6B9D"), unsafe_allow_html=True)

    tab_data, tab_struct, tab_stats, tab_dist = st.tabs(
        ["📋 Data Table", "🧱 Structure & Quality", "📈 Statistics", "🥧 Species Distribution"]
    )

    with tab_data:
        f1, f2, f3 = st.columns([2, 2, 1])
        species_sel = f1.multiselect("Filter by species", SPECIES, default=SPECIES,
                                     help="Show only the selected species.")
        sort_col = f2.selectbox("Sort by", ["(original order)"] + FEATURES + [TARGET])
        ascending = f3.checkbox("Ascending", value=True)

        with st.expander("🎚️ Filter by measurement range"):
            data = df[df[TARGET].isin(species_sel)]
            cols = st.columns(2)
            for i, feat in enumerate(FEATURES):
                lo, hi = float(df[feat].min()), float(df[feat].max())
                rng = cols[i % 2].slider(feat, lo, hi, (lo, hi), step=0.1, key=f"rng_{feat}")
                data = data[data[feat].between(rng[0], rng[1])]
        if sort_col != "(original order)":
            data = data.sort_values(sort_col, ascending=ascending)

        st.markdown(f"**Showing {len(data)} of {len(df)} rows**")
        if data.empty:
            st.warning("No rows match the current filters. Please widen the filters.")
        else:
            show_df(data, hide_index=True)
            st.download_button("⬇️ Download filtered data (CSV)", data.to_csv(index=False).encode("utf-8"),
                               file_name="iris_filtered.csv", mime="text/csv")

    with tab_struct:
        a, b = st.columns(2)
        with a:
            st.markdown("**Dimensions**")
            st.write(f"{ov['rows']} rows × {ov['columns']} columns")
            st.markdown("**Column names and data types**")
            show_df(eda.dtype_table(df), hide_index=True)
        with b:
            st.markdown("**Missing value analysis**")
            show_df(eda.missing_table(df), hide_index=True)
            st.markdown("**Duplicate record analysis**")
            dups = eda.duplicate_rows(df)
            if dups.empty:
                st.success("No duplicate rows found.")
            else:
                st.info(f"{ov['duplicates']} duplicate row(s) found (shown below with their twin). "
                        "They are genuine measurements, so they are kept.")
                show_df(dups)

    with tab_stats:
        st.markdown("**Descriptive statistics**")
        show_df(eda.describe_table(df))
        a, b = st.columns(2)
        a.markdown("**Mean by species**")
        a.dataframe(eda.species_summary(df))
        b.markdown("**Standard deviation by species**")
        b.dataframe(eda.species_std(df))

    with tab_dist:
        a, b = st.columns(2)
        with a:
            show_plot(eda.fig_species_distribution(df), key="exp_pie")
        with b:
            show_plot(eda.fig_species_bar(df), key="exp_bar")
        st.caption("The dataset is perfectly balanced: every species has the same number of samples.")


# ============================================================================
# Page D - Exploratory Data Analysis
# ============================================================================
def page_eda(df, best, comp):
    hero("🔍 Exploratory Data Analysis", "Interactive charts - pick features and chart types.")
    tabs = st.tabs(["🔵 Scatter Plots", "📊 Distributions", "📦 Boxplots", "🔥 Correlation",
                    "🔗 Pairwise", "🌺 Species Comparison"])

    # --- Scatter ----------------------------------------------------------
    with tabs[0]:
        c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
        x = c1.selectbox("X axis", FEATURES, index=2, key="sc_x")
        y = c2.selectbox("Y axis", FEATURES, index=3, key="sc_y")
        trend = c3.checkbox("Trend lines", help="Adds a least-squares line for each species.")
        marg = c4.checkbox("Marginals", help="Adds boxplots on the axes.")
        if x == y:
            st.warning("Choose two different features for the X and Y axes.")
        else:
            show_plot(eda.fig_scatter(df, x, y, trend, marg), key="sc_fig")
            r = df[[x, y]].corr().iloc[0, 1]
            st.caption(f"Overall correlation between the two features: **r = {r:.2f}**")

    # --- Distributions ----------------------------------------------------
    with tabs[1]:
        c1, c2, c3 = st.columns([2, 2, 1])
        feat = c1.selectbox("Feature", FEATURES, index=2, key="dist_f")
        kind = c2.radio("Chart type", ["Histogram", "Box", "Violin", "ECDF"], horizontal=True)
        bins = c3.slider("Bins", 5, 40, 20, disabled=(kind != "Histogram"))
        figs = {
            "Histogram": lambda: eda.fig_histogram(df, feat, bins),
            "Box": lambda: eda.fig_box(df, feat),
            "Violin": lambda: eda.fig_violin(df, feat),
            "ECDF": lambda: eda.fig_ecdf(df, feat),
        }
        show_plot(figs[kind](), key="dist_fig")
        with st.expander("📚 Seaborn distribution grid (all features)"):
            st.pyplot(cached_sns("distributions"))

    # --- Boxplots ---------------------------------------------------------
    with tabs[2]:
        show_plot(eda.fig_all_boxplots(df), key="box_all")
        c1, c2 = st.columns([2, 1])
        feat = c1.selectbox("Zoom into one feature", FEATURES, index=2, key="box_f")
        pts = c2.selectbox("Show points", ["all", "outliers", "suspectedoutliers", False],
                           format_func=lambda v: "none" if v is False else str(v))
        show_plot(eda.fig_box(df, feat, pts), key="box_one")
        with st.expander("📚 Seaborn boxplots"):
            st.pyplot(cached_sns("boxplots"))

    # --- Correlation ------------------------------------------------------
    with tabs[3]:
        c1, c2 = st.columns(2)
        method = c1.selectbox("Correlation method", ["pearson", "spearman", "kendall"])
        sp = c2.selectbox("Data subset", ["All"] + SPECIES)
        show_plot(eda.fig_corr_heatmap(df, method, sp), key="corr_fig")
        a, b, r = eda.top_correlated_pair(df)
        st.info(f"Strongest correlation between two features (all data): **{a}** and **{b}** "
                f"(Pearson r = {r:.2f}).")
        with st.expander("📚 Seaborn heatmap"):
            st.pyplot(cached_sns("heatmap"))

    # --- Pairwise ---------------------------------------------------------
    with tabs[4]:
        chosen = st.multiselect("Features to include", FEATURES, default=FEATURES,
                                help="Select at least two features.")
        if len(chosen) < 2:
            st.warning("Please select at least two features.")
        else:
            show_plot(eda.fig_scatter_matrix(df, chosen), key="pair_fig")
        with st.expander("📚 Seaborn pairplot (static)"):
            st.pyplot(cached_sns("pairplot"))

    # --- Species comparison -----------------------------------------------
    with tabs[5]:
        show_plot(eda.fig_species_means(df), key="cmp_means")
        a, b = st.columns(2)
        with a:
            show_plot(eda.fig_sepal_vs_petal(df), key="cmp_sp")
        with b:
            show_plot(eda.fig_radar(df), key="cmp_radar")
        st.markdown("#### 3-D feature space")
        c1, c2, c3 = st.columns(3)
        x3 = c1.selectbox("X", FEATURES, index=0, key="x3")
        y3 = c2.selectbox("Y", FEATURES, index=2, key="y3")
        z3 = c3.selectbox("Z", FEATURES, index=3, key="z3")
        if len({x3, y3, z3}) < 3:
            st.warning("Choose three different features for the 3-D chart.")
        else:
            show_plot(eda.fig_scatter_3d(df, x3, y3, z3), key="cmp_3d")
        st.markdown("#### Summary table - mean by species")
        st.dataframe(eda.species_summary(df))


# ============================================================================
# Page E - Model Performance
# ============================================================================
def page_models(df, best, comp):
    hero("🤖 Model Performance", "Four classifiers evaluated on unseen test data.")
    metrics, details, split = comp["metrics"], comp["details"], comp["split"]
    best_name = comp["best_model_name"]
    top = metrics.iloc[0]

    st.markdown(
        f'<div class="best-banner">🏆 <b>Best model: {best_name}</b> - Accuracy {pct(top["Accuracy"])}, '
        f'F1-score {top["F1-Score"]:.4f}. Selected by highest test F1-score '
        f'(ties broken by accuracy, then cross-validation accuracy).</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(metric_card("Accuracy", pct(top["Accuracy"]), PRIMARY, best_name,
                            "Share of test flowers classified correctly"), unsafe_allow_html=True)
    c2.markdown(metric_card("Precision", pct(top["Precision"]), ACCENT, "weighted average",
                            "Of the flowers predicted as a species, how many were right"), unsafe_allow_html=True)
    c3.markdown(metric_card("Recall", pct(top["Recall"]), "#2ECC71", "weighted average",
                            "Of the flowers of a species, how many were found"), unsafe_allow_html=True)
    c4.markdown(metric_card("F1-Score", f'{top["F1-Score"]:.4f}', "#FF6B9D", "weighted average",
                            "Harmonic mean of precision and recall"), unsafe_allow_html=True)

    st.markdown("### 📋 All models")
    table = metrics.copy()
    table.insert(0, "Rank", range(1, len(table) + 1))
    table["Model"] = [("🏆 " + m) if m == best_name else m for m in table["Model"]]
    pc = lambda label: st.column_config.ProgressColumn(label, min_value=0.0, max_value=1.0, format="%.4f")
    show_df(
        table, hide_index=True,
        column_config={
            "Accuracy": pc("Accuracy"), "Precision": pc("Precision"),
            "Recall": pc("Recall"), "F1-Score": pc("F1-Score"),
            "CV Accuracy (mean)": st.column_config.NumberColumn(format="%.4f"),
            "CV Accuracy (std)": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    st.caption(
        f"Test set: {split['test_size']} flowers ({int(split['test_fraction']*100)}%) · "
        f"Training set: {split['train_size']} flowers · random_state = {split['random_state']} · "
        f"CV = {split['cv_folds']}-fold on the training set only."
    )

    st.markdown("### 📊 Model comparison")
    metric_cols = ["Accuracy", "Precision", "Recall", "F1-Score"]
    long = metrics.melt(id_vars="Model", value_vars=metric_cols, var_name="Metric", value_name="Score")
    sel = st.multiselect("Metrics to display", metric_cols, default=metric_cols)
    if sel:
        long = long[long["Metric"].isin(sel)]
        fig = px.bar(long, x="Model", y="Score", color="Metric", barmode="group", text_auto=".3f",
                     color_discrete_sequence=[PRIMARY, ACCENT, "#2ECC71", "#FF6B9D"],
                     category_orders={"Model": metrics["Model"].tolist()})
        fig.update_yaxes(range=[max(0, long["Score"].min() - 0.1), 1.02])
        eda_fig = fig.update_layout(title="Model Comparison on the Test Set", template=eda.PLOTLY_TEMPLATE,
                                    height=470, font=eda.FONT, paper_bgcolor="rgba(0,0,0,0)")
        show_plot(eda_fig, key="mod_cmp")
    else:
        st.warning("Select at least one metric.")

    cv_fig = go.Figure(go.Bar(
        x=metrics["Model"], y=metrics["CV Accuracy (mean)"],
        error_y=dict(type="data", array=metrics["CV Accuracy (std)"]),
        marker_color=[("#F5B700" if m == best_name else PRIMARY) for m in metrics["Model"]],
        text=metrics["CV Accuracy (mean)"].map(lambda v: f"{v:.3f}"), textposition="outside",
    ))
    cv_fig.update_layout(title=f"{split['cv_folds']}-Fold Cross-Validation Accuracy (training data)",
                         yaxis_title="Accuracy", xaxis_title="Model", template=eda.PLOTLY_TEMPLATE,
                         height=420, font=eda.FONT, paper_bgcolor="rgba(0,0,0,0)")
    cv_fig.update_yaxes(range=[max(0, (metrics["CV Accuracy (mean)"] - metrics["CV Accuracy (std)"]).min() - 0.1), 1.05])
    show_plot(cv_fig, key="mod_cv")

    st.markdown("### 🧩 Confusion matrix & classification report per model")
    names = metrics["Model"].tolist()
    tabs = st.tabs([("🏆 " if n == best_name else "") + n for n in names])
    for tab, name in zip(tabs, names):
        with tab:
            d = details[name]
            row = metrics[metrics["Model"] == name].iloc[0]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{row['Accuracy']:.4f}")
            m2.metric("Precision", f"{row['Precision']:.4f}")
            m3.metric("Recall", f"{row['Recall']:.4f}")
            m4.metric("F1-Score", f"{row['F1-Score']:.4f}")
            a, b = st.columns([1, 1])
            with a:
                cm = d["confusion_matrix"]
                fig = px.imshow(cm, x=SPECIES, y=SPECIES, text_auto=True, color_continuous_scale="Purples",
                                labels=dict(x="Predicted species", y="Actual species", color="Count"))
                fig.update_layout(title=f"Confusion Matrix - {name}", template=eda.PLOTLY_TEMPLATE,
                                  height=430, font=eda.FONT, paper_bgcolor="rgba(0,0,0,0)")
                show_plot(fig, key=f"cm_{name}")
                wrong = int(cm.sum() - np.trace(cm))
                st.caption(f"{wrong} of {int(cm.sum())} test flowers misclassified.")
            with b:
                st.markdown("**Classification report**")
                rep = pd.DataFrame(d["report_dict"]).T.round(3)
                rep["support"] = rep["support"].astype(int)
                show_df(rep)
                with st.expander("Plain-text report"):
                    st.code(d["report_text"])

    with st.expander("🛡️ Evaluation methodology (how data leakage was avoided)"):
        st.markdown(
            "- The data is split **80:20 (stratified)** *before* any model sees it.\n"
            "- Feature scaling is part of a scikit-learn **Pipeline**, so the scaler is fitted on the "
            "training data only and then applied to the test data.\n"
            "- Cross-validation uses only the training set; the test set is used once for the final "
            "comparison.\n"
            "- All numbers on this page were generated by the trained models - nothing is hard-coded.\n"
            f"- Training time stamp: **{comp['trained_at']}**."
        )


# ============================================================================
# Page F - Flower Prediction
# ============================================================================
def _set_preset(species: str, data: pd.DataFrame):
    """Callback: fill the inputs with the typical (median) flower of a species."""
    sub = data[data[TARGET] == species]
    st.session_state.flower = {f: round(float(sub[f].median()), 1) for f in FEATURES}
    st.session_state.widget_ver += 1


def page_predict(df, best, comp):
    hero("🔮 Flower Prediction", "Enter the measurements of a flower and let the model identify the species.")
    stats = df[FEATURES].agg(["min", "max", "median"])
    best_name = comp["best_model_name"]

    if "flower" not in st.session_state:
        st.session_state.flower = {f: round(float(stats.loc["median", f]), 1) for f in FEATURES}
        st.session_state.widget_ver = 0

    left, right = st.columns([2, 3], gap="large")

    with left:
        st.markdown("### 🌿 Flower measurements")
        other = [n for n in comp["models"] if n != best_name]
        choice = st.selectbox("Model", [f"{best_name} (best model)"] + other,
                              help="The best-performing model is selected by default.")
        model_name = best_name if choice.endswith("(best model)") else choice

        mode = st.radio("Input method", ["Sliders", "Number inputs"], horizontal=True)
        st.caption("Quick fill with a typical flower:")
        pc = st.columns(3)
        for col, sp in zip(pc, SPECIES):
            col.button(f"{SPECIES_EMOJI[sp]} {sp}", on_click=_set_preset, args=(sp, df),
                       key=f"preset_{sp}")

        ver = st.session_state.widget_ver
        values = {}
        with st.form("predict_form"):
            for feat in FEATURES:
                lo_d, hi_d = float(stats.loc["min", feat]), float(stats.loc["max", feat])
                cur = st.session_state.flower[feat]
                tip = f"Range in the dataset: {lo_d:.1f} - {hi_d:.1f} cm"
                key = f"{mode}_{feat}_{ver}"
                if mode == "Sliders":
                    lo, hi = round(max(0.1, lo_d - 0.5), 1), round(hi_d + 1.0, 1)
                    values[feat] = st.slider(feat, lo, hi, float(min(max(cur, lo), hi)), 0.1, help=tip, key=key)
                else:
                    values[feat] = st.number_input(feat, 0.0, 20.0, float(cur), 0.1, format="%.1f",
                                                   help=tip, key=key)
            submitted = st.form_submit_button("🔍 Predict Species", type="primary")

        if submitted:
            problems = ml.validate_inputs(values)
            if problems:
                st.session_state.pop("prediction", None)
                for p in problems:
                    st.error(p)
            else:
                st.session_state.flower = dict(values)
                try:
                    species, proba = ml.predict_species(comp["models"][model_name], values)
                    st.session_state.prediction = {
                        "values": dict(values), "species": species, "proba": proba, "model": model_name,
                    }
                except Exception as exc:  # defensive: never crash the dashboard
                    st.error(f"Prediction failed: {exc}")

        # Warn when inputs are outside the training range
        outside = [f for f in FEATURES
                   if values[f] < stats.loc["min", f] or values[f] > stats.loc["max", f]]
        if outside:
            st.warning("Outside the range seen in the training data: " + ", ".join(outside) +
                       ". The prediction may be less reliable.")

    with right:
        pred = st.session_state.get("prediction")
        if not pred:
            st.markdown("### 🎯 Prediction result")
            st.info("Set the four measurements on the left and click **Predict Species** to see the result.")
            show_plot(_position_fig(df, None), key="pred_pos_empty")
            return
        _render_prediction(df, pred, comp)


def _position_fig(df, values):
    """Petal scatter with (optionally) the user's flower marked as a star."""
    fx, fy = FEATURES[2], FEATURES[3]
    fig = px.scatter(df, x=fx, y=fy, color=TARGET, color_discrete_map=SPECIES_COLORS,
                     category_orders={TARGET: SPECIES}, opacity=0.75)
    fig.update_traces(marker=dict(size=9, line=dict(width=1, color="white")))
    if values:
        fig.add_trace(go.Scatter(
            x=[values[fx]], y=[values[fy]], mode="markers", name="Your flower",
            marker=dict(symbol="star", size=24, color="#FFD700", line=dict(width=2, color="#2D2A4A")),
        ))
    fig.update_layout(title="Where your flower sits among the dataset (petal measurements)",
                      template=eda.PLOTLY_TEMPLATE, height=400, font=eda.FONT,
                      paper_bgcolor="rgba(0,0,0,0)", legend_title_text="Species")
    return fig


def _render_prediction(df, pred, comp):
    species, proba, values, model_name = pred["species"], pred["proba"], pred["values"], pred["model"]
    conf = proba[species]
    color = SPECIES_COLORS[species]

    st.markdown("### 🎯 Prediction result")
    st.markdown(
        f'<div class="result-card" style="background: linear-gradient(135deg, {color}, #2D2A4A);">'
        f'<div class="emoji">{SPECIES_EMOJI[species]}</div>'
        f'<div class="name">Iris {species}</div>'
        f'<div class="conf">Confidence: <b>{conf * 100:.1f}%</b> · Model: {model_name}</div></div>',
        unsafe_allow_html=True,
    )
    st.write("")

    # Probabilities --------------------------------------------------------
    prob_df = pd.DataFrame({"Species": list(proba.keys()), "Probability": list(proba.values())})
    prob_df = prob_df.set_index("Species").reindex(SPECIES).reset_index()
    fig = px.bar(prob_df, x="Probability", y="Species", orientation="h", color="Species",
                 color_discrete_map=SPECIES_COLORS, text=prob_df["Probability"].map(lambda p: f"{p:.1%}"))
    fig.update_xaxes(range=[0, 1.05], tickformat=".0%")
    fig.update_layout(title="Prediction probabilities", showlegend=False, template=eda.PLOTLY_TEMPLATE,
                      height=260, font=eda.FONT, margin=dict(l=20, r=20, t=50, b=20),
                      paper_bgcolor="rgba(0,0,0,0)")
    show_plot(fig, key="pred_prob")

    # Explanation ----------------------------------------------------------
    means, stds = eda.species_summary(df), eda.species_std(df)
    ranking = eda.feature_ranking(df)
    top_feat = ranking.loc[0, "Feature"]
    closest_top = (means[top_feat] - values[top_feat]).abs().idxmin()

    ordered = sorted(proba.items(), key=lambda kv: kv[1], reverse=True)
    if conf >= 0.9:
        certainty = "The model is very confident in this result."
    elif conf >= 0.7:
        certainty = "The model is fairly confident in this result."
    else:
        certainty = (f"The model is **not very certain**: the flower lies between "
                     f"**{ordered[0][0]}** and **{ordered[1][0]}** ({ordered[1][1]:.1%} for the runner-up).")
    st.markdown("#### 💡 Explanation")
    st.markdown(
        f"{model_name} predicts **Iris {species}** with **{conf:.1%}** probability. {certainty}  \n"
        f"The most discriminative feature in this dataset is **{top_feat}**. Your value "
        f"(**{values[top_feat]:.1f} cm**) is closest to the **{closest_top}** average "
        f"(**{means.loc[closest_top, top_feat]:.2f} cm**).  \n\n*{SPECIES_INFO[species]}*"
    )

    comp_rows = []
    for feat in FEATURES:
        closest = (means[feat] - values[feat]).abs().idxmin()
        comp_rows.append({"Feature": feat, "Your value": values[feat],
                          **{f"{sp} avg": means.loc[sp, feat] for sp in SPECIES},
                          "Closest species": closest})
    with st.expander("📏 Your measurements vs. species averages", expanded=True):
        show_df(pd.DataFrame(comp_rows), hide_index=True)

    show_plot(_position_fig(df, values), key="pred_pos")

    # All models ------------------------------------------------------------
    with st.expander("🤝 What do the other models say?"):
        rows = []
        for name, mdl in comp["models"].items():
            sp, pr = ml.predict_species(mdl, values)
            rows.append({"Model": name, "Predicted species": sp, "Confidence": f"{pr[sp]:.1%}"})
        show_df(pd.DataFrame(rows), hide_index=True)
        if len({r["Predicted species"] for r in rows}) == 1:
            st.success("All four models agree.")
        else:
            st.warning("The models disagree - this flower is probably close to a species boundary.")


# ============================================================================
# Page G - Project Insights
# ============================================================================
def page_insights(df, best, comp):
    hero("💡 Project Insights", "Key findings - every statement below is computed from the data and models.")
    ranking = eda.feature_ranking(df)
    means, stds = eda.species_summary(df), eda.species_std(df)
    metrics, split = comp["metrics"], comp["split"]
    best_name = comp["best_model_name"]
    top = metrics.iloc[0]
    f1_name, f2_name = ranking.loc[0, "Feature"], ranking.loc[1, "Feature"]

    # 1. Discriminative features ---------------------------------------------
    st.markdown("### 🥇 Most discriminative features")
    a, b = st.columns([3, 2])
    with a:
        show_plot(eda.fig_feature_ranking(ranking), key="ins_rank")
    with b:
        st.markdown(card(
            "What this means",
            f"<p>The two most useful features are <b>{f1_name}</b> (F = {ranking.loc[0, 'ANOVA F-score']:.1f}) "
            f"and <b>{f2_name}</b> (F = {ranking.loc[1, 'ANOVA F-score']:.1f}). "
            f"<b>{ranking.iloc[-1]['Feature']}</b> separates the species least "
            f"(F = {ranking.iloc[-1]['ANOVA F-score']:.1f}).</p>"
            "<p>A higher ANOVA F-score means the species differ much more <i>between</i> each other than "
            "<i>within</i> themselves.</p>", PRIMARY), unsafe_allow_html=True)
        show_df(ranking.assign(**{"p-value": ranking["p-value"].map(lambda p: f"{p:.2e}")}), hide_index=True)

    rf = comp["models"].get("Random Forest")
    if rf is not None:
        imp = pd.DataFrame({"Feature": FEATURES, "Importance": rf.named_steps["clf"].feature_importances_})
        imp = imp.sort_values("Importance")
        fig = px.bar(imp, x="Importance", y="Feature", orientation="h", text=imp["Importance"].map(lambda v: f"{v:.3f}"),
                     color="Importance", color_continuous_scale="Teal")
        fig.update_layout(title="Random Forest feature importances (learned by the model)",
                          coloraxis_showscale=False, template=eda.PLOTLY_TEMPLATE, height=330,
                          font=eda.FONT, paper_bgcolor="rgba(0,0,0,0)")
        show_plot(fig, key="ins_rf")

    # 2. Species differences -----------------------------------------------------
    st.markdown("### 🌺 Species-wise measurement differences")
    a, b = st.columns([3, 2])
    with a:
        hm = px.imshow(means.T, text_auto=".2f", color_continuous_scale="Purples", aspect="auto",
                       labels=dict(x="Species", y="Feature", color="Mean (cm)"))
        hm.update_layout(title="Average measurements by species", template=eda.PLOTLY_TEMPLATE,
                         height=380, font=eda.FONT, paper_bgcolor="rgba(0,0,0,0)")
        show_plot(hm, key="ins_means")
    with b:
        pl, pw = FEATURES[2], FEATURES[3]
        st.markdown(card("Key differences", bullets([
            f"Average <b>petal length</b> grows from <b>{means.loc['Setosa', pl]:.2f} cm</b> (Setosa) to "
            f"<b>{means.loc['Versicolor', pl]:.2f} cm</b> (Versicolor) and "
            f"<b>{means.loc['Virginica', pl]:.2f} cm</b> (Virginica).",
            f"Average <b>petal width</b> goes {means.loc['Setosa', pw]:.2f} → "
            f"{means.loc['Versicolor', pw]:.2f} → {means.loc['Virginica', pw]:.2f} cm.",
            f"Setosa has the <i>widest</i> sepals ({means.loc['Setosa', FEATURES[1]]:.2f} cm) but the "
            f"<i>smallest</i> petals.",
            f"Virginica has the longest sepals on average ({means.loc['Virginica', FEATURES[0]]:.2f} cm).",
        ]), "#FF6B9D"), unsafe_allow_html=True)

    # 3. Best model ------------------------------------------------------------------
    st.markdown("### 🏆 Best-performing model")
    cm = comp["details"][best_name]["confusion_matrix"]
    wrong = int(cm.sum() - np.trace(cm))
    tied = metrics[np.isclose(metrics["Accuracy"], top["Accuracy"])]["Model"].tolist()
    note = ""
    if len(tied) > 1:
        note = ("<p>Note: " + ", ".join(tied) + " reached the same test accuracy, so the choice between them "
                "rests on the F1-score and cross-validation tie-breakers.</p>")
    st.markdown(card(
        best_name,
        f"<p>Test accuracy <b>{pct(top['Accuracy'])}</b> · precision <b>{top['Precision']:.4f}</b> · recall "
        f"<b>{top['Recall']:.4f}</b> · F1 <b>{top['F1-Score']:.4f}</b> · CV accuracy "
        f"<b>{top['CV Accuracy (mean)']:.4f} ± {top['CV Accuracy (std)']:.4f}</b>.</p>"
        f"<p>It misclassified <b>{wrong}</b> of {split['test_size']} test flowers. "
        f"With such a small test set, a one-flower difference changes accuracy by "
        f"{100 / split['test_size']:.1f} percentage points.</p>{note}", "#F5B700"), unsafe_allow_html=True)

    # 4. EDA observations ----------------------------------------------------------------
    st.markdown("### 🔎 Important observations from EDA")
    ov = eda.dataset_overview(df)
    pa, pb, r = eda.top_correlated_pair(df)
    counts = df[TARGET].value_counts()
    balanced = counts.nunique() == 1
    set_max = df.loc[df[TARGET] == "Setosa", pl].max()
    others_min = df.loc[df[TARGET] != "Setosa", pl].min()
    ov_vv_len = eda.range_overlap(df, pl, "Versicolor", "Virginica")
    ov_vv_wid = eda.range_overlap(df, pw, "Versicolor", "Virginica")
    ov_vv_sep = eda.range_overlap(df, FEATURES[0], "Versicolor", "Virginica")
    obs = [
        f"The dataset has <b>{ov['rows']}</b> rows, <b>{ov['missing']}</b> missing values and "
        f"<b>{ov['duplicates']}</b> duplicate row(s).",
        ("Classes are <b>perfectly balanced</b> (" + ", ".join(f"{k}: {v}" for k, v in counts.items()) + ")."
         if balanced else "Classes are <b>imbalanced</b> (" + ", ".join(f"{k}: {v}" for k, v in counts.items()) + ")."),
        f"The strongest feature-to-feature correlation is <b>{pa}</b> vs <b>{pb}</b> (r = {r:.2f}).",
        (f"<b>Setosa is linearly separable</b>: its largest petal length ({set_max:.1f} cm) is smaller than the "
         f"smallest petal length of the other species ({others_min:.1f} cm)."
         if set_max < others_min else
         f"Setosa's petal length ({set_max:.1f} cm max) overlaps with other species (min {others_min:.1f} cm)."),
        f"<b>Versicolor and Virginica overlap</b>: shared range of {ov_vv_len:.1f} cm in petal length, "
        f"{ov_vv_wid:.1f} cm in petal width and {ov_vv_sep:.1f} cm in sepal length - the reason most "
        f"classification mistakes happen between these two species.",
        "Petal measurements separate the species much better than sepal measurements; sepal width is the "
        "weakest single feature.",
    ]
    st.markdown(card("Observations", bullets(obs), ACCENT), unsafe_allow_html=True)

    st.markdown("#### Petal length by species")
    show_plot(eda.fig_box(df, pl), key="ins_box")


# ============================================================================
# Navigation
# ============================================================================
PAGES = {
    "🏠 Home / Overview": page_home,
    "ℹ️ About Project": page_about,
    "🗂️ Dataset Explorer": page_explorer,
    "🔍 Exploratory Data Analysis": page_eda,
    "🤖 Model Performance": page_models,
    "🔮 Flower Prediction": page_predict,
    "💡 Project Insights": page_insights,
}


def main():
    try:
        df = load_data()
        best, comp = load_models()
    except Exception as exc:
        st.error(f"Could not start the application: {exc}")
        st.info("Try running `python train.py` in the terminal, then refresh this page.")
        st.stop()

    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand"><div class="logo">🌸</div>'
            '<div class="t">Iris Classifier</div>'
            '<div class="s">Machine Learning Dashboard</div></div>',
            unsafe_allow_html=True,
        )
        page = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
        st.divider()
        st.caption("Best model")
        st.markdown(f"**🏆 {comp['best_model_name']}**")
        st.caption(f"Test accuracy: {pct(comp['metrics'].iloc[0]['Accuracy'])}")
        st.divider()
        with st.expander("⚙️ Maintenance"):
            st.caption("Re-download the data and retrain every model.")
            if st.button("🔄 Retrain models"):
                with st.spinner("Training ..."):
                    ml.train_pipeline(data_loader.get_dataset(force_refresh=True))
                st.cache_data.clear()
                st.cache_resource.clear()
                st.session_state.pop("prediction", None)
                st.rerun()
        st.caption("Oasis Infobyte · Data Science Internship")

    PAGES[page](df, best, comp)
    st.markdown('<div class="footer">Iris Flower Classification · Built with Python, Scikit-learn, '
                'Plotly & Streamlit · Oasis Infobyte Data Science Internship</div>', unsafe_allow_html=True)


main()
