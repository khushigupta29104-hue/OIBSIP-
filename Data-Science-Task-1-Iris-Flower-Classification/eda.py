"""
eda.py
------
Exploratory Data Analysis helpers.

* Table helpers  -> return pandas DataFrames / dicts (shape, dtypes, missing, ...)
* Plotly figures -> interactive charts used by the Streamlit dashboard
* Seaborn / Matplotlib figures -> static statistical plots (also saved to assets/)
"""

import matplotlib

matplotlib.use("Agg")  # non-interactive backend: safe on any machine

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots
from sklearn.feature_selection import f_classif, mutual_info_classif

from utils import ASSETS_DIR, FEATURES, SPECIES, SPECIES_COLORS, TARGET, ensure_dirs

PLOTLY_TEMPLATE = "plotly_white"
FONT = dict(family="Segoe UI, Arial, sans-serif", size=13, color="#2D2A4A")


# ============================================================================
# Tables
# ============================================================================
def dataset_overview(df: pd.DataFrame) -> dict:
    """Key numbers shown on metric cards."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "features": len(FEATURES),
        "species": int(df[TARGET].nunique()),
        "missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
    }


def dtype_table(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": [str(t) for t in df.dtypes],
            "Non-Null Count": df.notna().sum().values,
            "Unique Values": df.nunique().values,
        }
    )


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    missing = df.isna().sum()
    return pd.DataFrame(
        {
            "Column": missing.index,
            "Missing Values": missing.values,
            "Missing %": (missing.values / len(df) * 100).round(2),
        }
    )


def duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """All rows that have an identical twin somewhere in the dataset."""
    return df[df.duplicated(keep=False)]


def describe_table(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURES].describe().T.round(3)


def species_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Mean of every feature for each species."""
    return df.groupby(TARGET)[FEATURES].mean().reindex(SPECIES).round(3)


def species_std(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(TARGET)[FEATURES].std().reindex(SPECIES).round(3)


def feature_ranking(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rank features by how well they separate the species.

    * ANOVA F-score  – between-species variance / within-species variance
    * Mutual information – non-linear dependency with the species label
    """
    X, y = df[FEATURES], df[TARGET]
    f_scores, p_values = f_classif(X, y)
    mi = mutual_info_classif(X, y, random_state=42)
    ranking = pd.DataFrame(
        {
            "Feature": FEATURES,
            "ANOVA F-score": f_scores.round(2),
            "p-value": p_values,
            "Mutual Information": mi.round(3),
        }
    )
    return ranking.sort_values("ANOVA F-score", ascending=False).reset_index(drop=True)


def top_correlated_pair(df: pd.DataFrame):
    """Return (feature_a, feature_b, r) for the strongest feature-feature correlation."""
    corr = df[FEATURES].corr()
    best = (None, None, 0.0)
    for i, a in enumerate(FEATURES):
        for b in FEATURES[i + 1:]:
            if abs(corr.loc[a, b]) > abs(best[2]):
                best = (a, b, float(corr.loc[a, b]))
    return best


def species_ranges(df: pd.DataFrame, feature: str) -> pd.DataFrame:
    """Min / max of a feature per species (used to check separability)."""
    out = df.groupby(TARGET)[feature].agg(["min", "max"]).reindex(SPECIES)
    return out


def range_overlap(df: pd.DataFrame, feature: str, sp_a: str, sp_b: str) -> float:
    """Width of the value range shared by two species (0 = perfectly separable)."""
    r = species_ranges(df, feature)
    low = max(r.loc[sp_a, "min"], r.loc[sp_b, "min"])
    high = min(r.loc[sp_a, "max"], r.loc[sp_b, "max"])
    return float(max(0.0, high - low))


# ============================================================================
# Plotly (interactive) figures
# ============================================================================
def _style(fig: go.Figure, title: str, height: int = 450) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=18)),
        template=PLOTLY_TEMPLATE,
        font=FONT,
        height=height,
        margin=dict(l=40, r=30, t=70, b=40),
        legend_title_text="Species",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def fig_species_distribution(df: pd.DataFrame) -> go.Figure:
    counts = df[TARGET].value_counts().reindex(SPECIES).reset_index()
    counts.columns = [TARGET, "Count"]
    fig = px.pie(
        counts, names=TARGET, values="Count", hole=0.55,
        color=TARGET, color_discrete_map=SPECIES_COLORS,
    )
    fig.update_traces(textinfo="label+value+percent")
    return _style(fig, "Species Distribution", 380)


def fig_species_bar(df: pd.DataFrame) -> go.Figure:
    counts = df[TARGET].value_counts().reindex(SPECIES).reset_index()
    counts.columns = [TARGET, "Count"]
    fig = px.bar(
        counts, x=TARGET, y="Count", color=TARGET, text="Count",
        color_discrete_map=SPECIES_COLORS,
    )
    fig.update_layout(showlegend=False)
    return _style(fig, "Number of Samples per Species", 380)


def fig_histogram(df: pd.DataFrame, feature: str, bins: int = 20) -> go.Figure:
    fig = px.histogram(
        df, x=feature, color=TARGET, nbins=bins, barmode="overlay", opacity=0.7,
        marginal="rug", color_discrete_map=SPECIES_COLORS,
        category_orders={TARGET: SPECIES},
    )
    fig.update_yaxes(title_text="Count")
    return _style(fig, f"Distribution of {feature}")


def fig_box(df: pd.DataFrame, feature: str, points: str = "all") -> go.Figure:
    fig = px.box(
        df, x=TARGET, y=feature, color=TARGET, points=points,
        color_discrete_map=SPECIES_COLORS, category_orders={TARGET: SPECIES},
    )
    fig.update_layout(showlegend=False)
    return _style(fig, f"{feature} by Species (Boxplot)")


def fig_violin(df: pd.DataFrame, feature: str) -> go.Figure:
    fig = px.violin(
        df, x=TARGET, y=feature, color=TARGET, box=True, points="all",
        color_discrete_map=SPECIES_COLORS, category_orders={TARGET: SPECIES},
    )
    fig.update_layout(showlegend=False)
    return _style(fig, f"{feature} by Species (Violin)")


def fig_ecdf(df: pd.DataFrame, feature: str) -> go.Figure:
    fig = px.ecdf(
        df, x=feature, color=TARGET, color_discrete_map=SPECIES_COLORS,
        category_orders={TARGET: SPECIES},
    )
    fig.update_yaxes(title_text="Cumulative proportion")
    return _style(fig, f"Cumulative Distribution of {feature}")


def fig_all_boxplots(df: pd.DataFrame) -> go.Figure:
    """One row of four boxplots – one per feature."""
    fig = make_subplots(rows=1, cols=4, subplot_titles=[f.replace(" (cm)", "") for f in FEATURES])
    for col, feat in enumerate(FEATURES, start=1):
        for sp in SPECIES:
            fig.add_trace(
                go.Box(
                    y=df.loc[df[TARGET] == sp, feat], name=sp,
                    marker_color=SPECIES_COLORS[sp], legendgroup=sp,
                    showlegend=(col == 1),
                ),
                row=1, col=col,
            )
    return _style(fig, "Boxplots of All Features by Species", 480)


def fig_scatter(
    df: pd.DataFrame, x: str, y: str, trendline: bool = False, marginals: bool = False
) -> go.Figure:
    fig = px.scatter(
        df, x=x, y=y, color=TARGET, symbol=TARGET,
        color_discrete_map=SPECIES_COLORS, category_orders={TARGET: SPECIES},
        marginal_x="box" if marginals else None,
        marginal_y="box" if marginals else None,
        hover_data={f: ":.1f" for f in FEATURES},
    )
    fig.update_traces(marker=dict(size=10, line=dict(width=1, color="white")), selector=dict(mode="markers"))
    if trendline:
        # Least-squares line per species (computed with NumPy - no extra library needed)
        for sp in SPECIES:
            sub = df[df[TARGET] == sp]
            if sub[x].nunique() < 2:
                continue
            slope, intercept = np.polyfit(sub[x], sub[y], 1)
            xs = np.linspace(sub[x].min(), sub[x].max(), 20)
            line = go.Scatter(
                x=xs, y=slope * xs + intercept, mode="lines", name=f"{sp} trend",
                line=dict(color=SPECIES_COLORS[sp], dash="dash", width=2), showlegend=False,
            )
            if marginals:
                fig.add_trace(line, row=2, col=1)  # main panel of the marginal layout
            else:
                fig.add_trace(line)
    return _style(fig, f"{y} vs {x}", 520)


def fig_scatter_3d(df: pd.DataFrame, x: str, y: str, z: str) -> go.Figure:
    fig = px.scatter_3d(
        df, x=x, y=y, z=z, color=TARGET, color_discrete_map=SPECIES_COLORS,
        category_orders={TARGET: SPECIES},
    )
    fig.update_traces(marker=dict(size=5, line=dict(width=0.5, color="white")))
    return _style(fig, "3-D Feature Space", 560)


def fig_corr_heatmap(df: pd.DataFrame, method: str = "pearson", species: str = "All") -> go.Figure:
    data = df if species == "All" else df[df[TARGET] == species]
    corr = data[FEATURES].corr(method=method).round(2)
    labels = [f.replace(" (cm)", "") for f in FEATURES]
    corr.index, corr.columns = labels, labels
    fig = px.imshow(
        corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        aspect="auto",
    )
    return _style(fig, f"{method.title()} Correlation Heatmap ({species} species)", 480)


def fig_scatter_matrix(df: pd.DataFrame, features=None) -> go.Figure:
    features = features or FEATURES
    fig = px.scatter_matrix(
        df, dimensions=features, color=TARGET, color_discrete_map=SPECIES_COLORS,
        category_orders={TARGET: SPECIES}, symbol=TARGET,
    )
    fig.update_traces(diagonal_visible=False, marker=dict(size=5, line=dict(width=0.5, color="white")))
    return _style(fig, "Pairwise Feature Relationships (Scatter Matrix)", 720)


def fig_species_means(df: pd.DataFrame) -> go.Figure:
    means = species_summary(df).reset_index().melt(
        id_vars=TARGET, var_name="Feature", value_name="Mean (cm)"
    )
    fig = px.bar(
        means, x="Feature", y="Mean (cm)", color=TARGET, barmode="group",
        text_auto=".2f", color_discrete_map=SPECIES_COLORS,
        category_orders={TARGET: SPECIES},
    )
    return _style(fig, "Average Measurements by Species")


def fig_sepal_vs_petal(df: pd.DataFrame) -> go.Figure:
    """Side-by-side comparison of the sepal plane and the petal plane."""
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=("Sepal: Length vs Width", "Petal: Length vs Width")
    )
    pairs = [(FEATURES[0], FEATURES[1]), (FEATURES[2], FEATURES[3])]
    for col, (fx, fy) in enumerate(pairs, start=1):
        for sp in SPECIES:
            sub = df[df[TARGET] == sp]
            fig.add_trace(
                go.Scatter(
                    x=sub[fx], y=sub[fy], mode="markers", name=sp, legendgroup=sp,
                    showlegend=(col == 1),
                    marker=dict(color=SPECIES_COLORS[sp], size=9, line=dict(width=1, color="white")),
                ),
                row=1, col=col,
            )
        fig.update_xaxes(title_text=fx, row=1, col=col)
        fig.update_yaxes(title_text=fy, row=1, col=col)
    return _style(fig, "Sepal vs Petal Measurements", 470)


def fig_radar(df: pd.DataFrame) -> go.Figure:
    """Radar chart of min-max-normalised species means."""
    means = species_summary(df)
    norm = (means - df[FEATURES].min()) / (df[FEATURES].max() - df[FEATURES].min())
    labels = [f.replace(" (cm)", "") for f in FEATURES]
    fig = go.Figure()
    for sp in SPECIES:
        vals = norm.loc[sp].tolist()
        fig.add_trace(
            go.Scatterpolar(
                r=vals + vals[:1], theta=labels + labels[:1], fill="toself",
                name=sp, line=dict(color=SPECIES_COLORS[sp]), opacity=0.6,
            )
        )
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])))
    return _style(fig, "Species Profile (normalised average measurements)", 470)


def fig_feature_ranking(ranking: pd.DataFrame) -> go.Figure:
    data = ranking.sort_values("ANOVA F-score")
    fig = px.bar(
        data, x="ANOVA F-score", y="Feature", orientation="h", text="ANOVA F-score",
        color="ANOVA F-score", color_continuous_scale="Purples",
    )
    fig.update_layout(coloraxis_showscale=False)
    return _style(fig, "Feature Importance for Species Separation (ANOVA F-score)", 380)


# ============================================================================
# Seaborn / Matplotlib (static) figures
# ============================================================================
_PALETTE = SPECIES_COLORS


def sns_pairplot(df: pd.DataFrame) -> plt.Figure:
    sns.set_theme(style="whitegrid")
    grid = sns.pairplot(
        df, hue=TARGET, hue_order=SPECIES, palette=_PALETTE,
        diag_kind="kde", corner=False, plot_kws=dict(s=40, alpha=0.8, edgecolor="white"),
    )
    grid.figure.suptitle("Seaborn Pairplot of the Iris Dataset", y=1.02, fontsize=16, weight="bold")
    return grid.figure


def sns_boxplots(df: pd.DataFrame) -> plt.Figure:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, feat in zip(axes.ravel(), FEATURES):
        sns.boxplot(
            data=df, x=TARGET, y=feat, hue=TARGET, order=SPECIES, hue_order=SPECIES,
            palette=_PALETTE, ax=ax, legend=False,
        )
        ax.set_title(f"{feat} by Species")
        ax.set_xlabel("Species")
        ax.set_ylabel(feat)
    fig.suptitle("Boxplots of Iris Features", fontsize=16, weight="bold")
    fig.tight_layout()
    return fig


def sns_heatmap(df: pd.DataFrame) -> plt.Figure:
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        df[FEATURES].corr(), annot=True, fmt=".2f", cmap="coolwarm",
        vmin=-1, vmax=1, linewidths=0.5, ax=ax,
    )
    ax.set_title("Correlation Heatmap of Iris Features", fontsize=14, weight="bold")
    fig.tight_layout()
    return fig


def sns_distributions(df: pd.DataFrame) -> plt.Figure:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, feat in zip(axes.ravel(), FEATURES):
        sns.histplot(
            data=df, x=feat, hue=TARGET, hue_order=SPECIES, palette=_PALETTE,
            kde=True, element="step", ax=ax,
        )
        ax.set_title(f"Distribution of {feat}")
        ax.set_xlabel(feat)
        ax.set_ylabel("Count")
    fig.suptitle("Feature Distributions by Species", fontsize=16, weight="bold")
    fig.tight_layout()
    return fig


def save_static_eda_plots(df: pd.DataFrame) -> list:
    """Save the Seaborn/Matplotlib charts as PNG files inside assets/."""
    ensure_dirs()
    jobs = {
        "pairplot.png": sns_pairplot,
        "boxplots.png": sns_boxplots,
        "correlation_heatmap.png": sns_heatmap,
        "feature_distributions.png": sns_distributions,
    }
    saved = []
    for name, func in jobs.items():
        fig = func(df)
        path = ASSETS_DIR / name
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        saved.append(path)
    return saved
