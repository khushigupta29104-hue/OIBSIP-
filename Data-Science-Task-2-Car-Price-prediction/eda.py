"""
eda.py
------
Exploratory Data Analysis and model-evaluation charts.

* Plotly builders (`fig_*`)   -> used by the Streamlit dashboard (interactive).
* `generate_insights`         -> plain-language observations computed from the data.
* `run_eda_report`            -> saves static Matplotlib/Seaborn charts to assets/eda/.

Run on its own:   python eda.py
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # no GUI needed -> works on any machine
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots

from preprocessing import DISPLAY_PRICE_COLUMN, FEATURE_LABELS, TARGET
from utils import CLEAN_DATA_PATH, COLOR_SEQUENCE, EDA_ASSETS_DIR, PALETTE, ensure_directories, setup_logging

logger = logging.getLogger(__name__)
logging.getLogger("matplotlib").setLevel(logging.WARNING)

PRICE = DISPLAY_PRICE_COLUMN  # price in lakh rupees (1 lakh = 100,000)
PRICE_LABEL = "Selling price (₹ lakh)"
LABELS = {
    PRICE: PRICE_LABEL, "Vehicle_Age": "Car age (years)", "Km_Driven": "Kilometres driven",
    "Km_Per_Year": "Kilometres per year", "Mileage_kmpl": "Mileage (km/l)", "Engine_cc": "Engine (cc)",
    "Max_Power_bhp": "Max power (bhp)", "Seats": "Seats", "Brand": "Brand", "Fuel_Type": "Fuel type",
    "Transmission": "Transmission", "Seller_Type": "Seller type", "Model": "Model",
}
NUMERIC_COLUMNS = ["Vehicle_Age", "Km_Driven", "Km_Per_Year", "Mileage_kmpl", "Engine_cc", "Max_Power_bhp", "Seats"]


# --------------------------------------------------------------------------- #
# Styling helper
# --------------------------------------------------------------------------- #
def _style(fig: go.Figure, title: str, height: int = 480) -> go.Figure:
    """Apply the shared look (fonts, colours, margins) to a Plotly figure."""
    fig.update_layout(
        title={"text": title, "x": 0.01, "font": {"size": 18, "color": PALETTE["dark"]}},
        template="plotly_white",
        font={"family": "Inter, Segoe UI, Arial, sans-serif", "size": 13, "color": PALETTE["dark"]},
        colorway=COLOR_SEQUENCE,
        height=height,
        margin={"l": 50, "r": 30, "t": 70, "b": 50},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        hoverlabel={"font_size": 13},
    )
    return fig


# --------------------------------------------------------------------------- #
# Interactive EDA charts
# --------------------------------------------------------------------------- #
def fig_price_distribution(df: pd.DataFrame, nbins: int = 50, log_x: bool = False, color: str | None = None):
    fig = px.histogram(df, x=PRICE, nbins=nbins, color=color, marginal="box", log_x=log_x,
                       color_discrete_sequence=COLOR_SEQUENCE, labels=LABELS, opacity=0.85)
    fig.update_traces(marker_line_width=0.5, marker_line_color="white", selector={"type": "histogram"})
    fig.update_layout(barmode="overlay" if color else "relative")
    return _style(fig, "Distribution of used-car selling prices")


def fig_brand_distribution(df: pd.DataFrame, top_n: int = 15):
    counts = df["Brand"].value_counts().head(top_n).reset_index()
    counts.columns = ["Brand", "Cars"]
    fig = px.bar(counts, x="Cars", y="Brand", orientation="h", color="Cars", text="Cars",
                 color_continuous_scale=["#C7D2FE", PALETTE["primary"], PALETTE["dark"]])
    fig.update_yaxes(categoryorder="total ascending")
    fig.update_layout(coloraxis_showscale=False)
    return _style(fig, f"Top {len(counts)} brands by number of listings", height=max(380, 28 * len(counts) + 120))


def fig_brand_price(df: pd.DataFrame, kind: str = "Box plot", top_n: int = 12, min_records: int = 20):
    """Brand-wise price comparison. `kind` is 'Box plot', 'Median price' or 'Average price'."""
    counts = df["Brand"].value_counts()
    brands = counts[counts >= min_records].head(top_n).index.tolist() or counts.head(top_n).index.tolist()
    sub = df[df["Brand"].isin(brands)]
    if kind == "Box plot":
        order = sub.groupby("Brand")[PRICE].median().sort_values(ascending=False).index.tolist()
        fig = px.box(sub, x="Brand", y=PRICE, color="Brand", category_orders={"Brand": order},
                     color_discrete_sequence=COLOR_SEQUENCE, labels=LABELS, points=False)
        fig.update_layout(showlegend=False)
    else:
        func = "median" if kind == "Median price" else "mean"
        agg = sub.groupby("Brand")[PRICE].agg(func).sort_values(ascending=False).reset_index()
        fig = px.bar(agg, x="Brand", y=PRICE, color=PRICE, text=agg[PRICE].round(1),
                     color_continuous_scale=["#C7D2FE", PALETTE["primary"], PALETTE["dark"]], labels=LABELS)
        fig.update_layout(coloraxis_showscale=False)
    return _style(fig, f"Brand-wise price comparison ({kind.lower()})")


def fig_category_comparison(df: pd.DataFrame, column: str, kind: str = "Box plot"):
    """Compare price across a category (fuel type, transmission, seller type)."""
    label = LABELS.get(column, column)
    order = df.groupby(column)[PRICE].median().sort_values(ascending=False).index.tolist()
    if kind == "Box plot":
        fig = px.box(df, x=column, y=PRICE, color=column, category_orders={column: order},
                     color_discrete_sequence=COLOR_SEQUENCE, labels=LABELS, points=False)
        fig.update_layout(showlegend=False)
    elif kind == "Violin":
        fig = px.violin(df, x=column, y=PRICE, color=column, category_orders={column: order}, box=True,
                        color_discrete_sequence=COLOR_SEQUENCE, labels=LABELS, points=False)
        fig.update_layout(showlegend=False)
    elif kind == "Number of cars":
        counts = df[column].value_counts().reset_index()
        counts.columns = [column, "Cars"]
        fig = px.pie(counts, names=column, values="Cars", hole=0.5, color_discrete_sequence=COLOR_SEQUENCE)
        fig.update_traces(textinfo="percent+label")
    else:
        func = "median" if kind == "Median price" else "mean"
        agg = df.groupby(column)[PRICE].agg(func).reindex(order).reset_index()
        counts = df[column].value_counts()
        agg["Cars"] = agg[column].map(counts)
        fig = px.bar(agg, x=column, y=PRICE, color=column, text=agg[PRICE].round(2), hover_data={"Cars": True},
                     color_discrete_sequence=COLOR_SEQUENCE, labels=LABELS)
        fig.update_layout(showlegend=False)
    return _style(fig, f"{label} comparison - {kind.lower()}")


def fig_age_vs_price(df: pd.DataFrame, color: str | None = "Fuel_Type", log_y: bool = False, max_points: int = 4000):
    """Scatter of price vs car age with the median price per age overlaid."""
    sample = df.sample(min(len(df), max_points), random_state=1)
    fig = px.scatter(sample, x="Vehicle_Age", y=PRICE, color=color, opacity=0.45, log_y=log_y,
                     color_discrete_sequence=COLOR_SEQUENCE, labels=LABELS, hover_data=["Model", "Km_Driven"])
    med = df.groupby("Vehicle_Age")[PRICE].median().reset_index()
    fig.add_trace(go.Scatter(x=med["Vehicle_Age"], y=med[PRICE], mode="lines+markers", name="Median price",
                             line={"color": PALETTE["dark"], "width": 3}, marker={"size": 7}))
    return _style(fig, "Selling price vs car age")


def fig_km_vs_price(df: pd.DataFrame, color: str | None = "Transmission", log_y: bool = False,
                    clip_outliers: bool = True, max_points: int = 4000):
    """Scatter of price vs kilometres driven (optionally hiding the extreme 1% of kilometres)."""
    data = df
    if clip_outliers:
        data = df[df["Km_Driven"] <= df["Km_Driven"].quantile(0.99)]
    sample = data.sample(min(len(data), max_points), random_state=1)
    fig = px.scatter(sample, x="Km_Driven", y=PRICE, color=color, opacity=0.45, log_y=log_y,
                     color_discrete_sequence=COLOR_SEQUENCE, labels=LABELS, hover_data=["Model", "Vehicle_Age"])
    bins = pd.cut(data["Km_Driven"], bins=15)
    trend = data.groupby(bins, observed=True).agg(x=("Km_Driven", "median"), y=(PRICE, "median")).reset_index(drop=True)
    fig.add_trace(go.Scatter(x=trend["x"], y=trend["y"], mode="lines+markers", name="Median price",
                             line={"color": PALETTE["dark"], "width": 3}))
    return _style(fig, "Selling price vs kilometres driven")


def fig_correlation_heatmap(df: pd.DataFrame, columns: list[str] | None = None, method: str = "spearman"):
    """Correlation heatmap of numeric columns (Spearman = robust to skewed data and outliers)."""
    columns = columns or (NUMERIC_COLUMNS + [PRICE])
    corr = df[columns].corr(method=method)
    names = [LABELS.get(c, c) for c in corr.columns]
    fig = px.imshow(corr.values, x=names, y=names, text_auto=".2f", zmin=-1, zmax=1, aspect="auto",
                    color_continuous_scale="RdBu_r")
    return _style(fig, f"Correlation heatmap ({method.title()})", height=560)


def fig_feature_distribution(df: pd.DataFrame, column: str, color: str | None = None, nbins: int = 40):
    if pd.api.types.is_numeric_dtype(df[column]) and df[column].nunique() > 12:
        fig = px.histogram(df, x=column, color=color, nbins=nbins, marginal="box", labels=LABELS,
                           color_discrete_sequence=COLOR_SEQUENCE, opacity=0.85)
        fig.update_layout(barmode="overlay" if color else "relative")
    else:
        counts = df.groupby([column] + ([color] if color and color != column else []), observed=True).size().reset_index(name="Cars")
        fig = px.bar(counts, x=column, y="Cars", color=color if color and color != column else column,
                     labels=LABELS, color_discrete_sequence=COLOR_SEQUENCE, barmode="group")
    return _style(fig, f"Distribution of {LABELS.get(column, column).lower()}")


def fig_outlier_boxplots(df: pd.DataFrame, columns: list[str] | None = None):
    """One box plot per numeric column (each on its own axis) to spot outliers."""
    columns = columns or [PRICE, "Vehicle_Age", "Km_Driven", "Mileage_kmpl", "Engine_cc", "Max_Power_bhp"]
    cols = 3
    rows = int(np.ceil(len(columns) / cols))
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=[LABELS.get(c, c) for c in columns],
                        horizontal_spacing=0.08, vertical_spacing=0.18)
    for i, col in enumerate(columns):
        fig.add_trace(go.Box(y=df[col], name=LABELS.get(col, col), marker_color=COLOR_SEQUENCE[i % len(COLOR_SEQUENCE)],
                             boxpoints="outliers", marker={"size": 3, "opacity": 0.5}, showlegend=False),
                      row=i // cols + 1, col=i % cols + 1)
    return _style(fig, "Outlier investigation - box plots", height=330 * rows + 60)


def fig_age_distribution(df: pd.DataFrame, color: str | None = None):
    return fig_feature_distribution(df, "Vehicle_Age", color)


def fig_km_distribution(df: pd.DataFrame, color: str | None = None):
    return fig_feature_distribution(df, "Km_Driven", color)


def fig_depreciation(df: pd.DataFrame):
    """Median price and number of cars at each age."""
    agg = df.groupby("Vehicle_Age").agg(median_price=(PRICE, "median"), cars=(PRICE, "size")).reset_index()
    agg = agg[agg["cars"] >= 10]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=agg["Vehicle_Age"], y=agg["cars"], name="Number of cars", marker_color="#C7D2FE"), secondary_y=True)
    fig.add_trace(go.Scatter(x=agg["Vehicle_Age"], y=agg["median_price"], name="Median price (₹ lakh)",
                             mode="lines+markers", line={"color": PALETTE["primary"], "width": 3}), secondary_y=False)
    fig.update_xaxes(title_text="Car age (years)")
    fig.update_yaxes(title_text=PRICE_LABEL, secondary_y=False)
    fig.update_yaxes(title_text="Number of cars", secondary_y=True, showgrid=False)
    return _style(fig, "How the typical price falls as cars get older")


# --------------------------------------------------------------------------- #
# Model-evaluation charts (inputs are in rupees; charts show lakh)
# --------------------------------------------------------------------------- #
def fig_model_comparison(results: pd.DataFrame, metric: str = "R2"):
    ordered = results.sort_values(metric, ascending=(metric != "R2"))
    values = ordered[metric] / (1e5 if metric in ("MAE", "RMSE") else 1)
    text = [f"{v:.3f}" if metric == "R2" else f"{v:,.2f}" for v in values]
    colors = [PALETTE["success"] if i == len(ordered) - 1 else PALETTE["primary"] for i in range(len(ordered))] \
        if metric == "R2" else [PALETTE["success"] if i == 0 else PALETTE["primary"] for i in range(len(ordered))]
    fig = go.Figure(go.Bar(x=values, y=ordered["Model"], orientation="h", marker_color=colors, text=text, textposition="outside"))
    unit = {"R2": "R² (higher is better)", "MAE": "MAE in ₹ lakh (lower is better)", "RMSE": "RMSE in ₹ lakh (lower is better)",
            "MSE": "MSE (lower is better)"}[metric]
    fig.update_xaxes(title_text=unit)
    return _style(fig, f"Model comparison - {metric}", height=360)


def fig_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray, name: str, max_points: int = 3000):
    y_true, y_pred = np.asarray(y_true) / 1e5, np.asarray(y_pred) / 1e5
    idx = np.random.default_rng(1).permutation(len(y_true))[:max_points]
    lim = max(y_true.max(), y_pred.max()) * 1.05
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_true[idx], y=y_pred[idx], mode="markers", name="Test cars",
                             marker={"color": PALETTE["primary"], "opacity": 0.45, "size": 6}))
    fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", name="Perfect prediction",
                             line={"color": PALETTE["accent"], "dash": "dash", "width": 2}))
    fig.update_xaxes(title_text="Actual price (₹ lakh)", range=[0, lim])
    fig.update_yaxes(title_text="Predicted price (₹ lakh)", range=[0, lim])
    return _style(fig, f"Actual vs predicted price - {name}", height=500)


def fig_residuals(y_true: np.ndarray, y_pred: np.ndarray, name: str, max_points: int = 3000):
    """Two residual views: residual vs predicted price, and the distribution of residuals."""
    y_true, y_pred = np.asarray(y_true) / 1e5, np.asarray(y_pred) / 1e5
    resid = y_true - y_pred
    idx = np.random.default_rng(1).permutation(len(resid))[:max_points]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Residuals vs predicted price", "Distribution of residuals"))
    fig.add_trace(go.Scatter(x=y_pred[idx], y=resid[idx], mode="markers", name="Residual",
                             marker={"color": PALETTE["purple"], "opacity": 0.45, "size": 6}), row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color=PALETTE["accent"], row=1, col=1)
    fig.add_trace(go.Histogram(x=resid, nbinsx=60, name="Residuals", marker_color=PALETTE["secondary"]), row=1, col=2)
    fig.update_xaxes(title_text="Predicted price (₹ lakh)", row=1, col=1)
    fig.update_yaxes(title_text="Actual - predicted (₹ lakh)", row=1, col=1)
    fig.update_xaxes(title_text="Residual (₹ lakh)", row=1, col=2)
    fig.update_yaxes(title_text="Number of cars", row=1, col=2)
    fig.update_layout(showlegend=False)
    return _style(fig, f"Residual analysis - {name}", height=470)


def fig_feature_importance(importance: pd.DataFrame, top_n: int = 12):
    imp = importance.head(top_n).iloc[::-1]
    fig = go.Figure(go.Bar(x=imp["Importance"], y=imp["Label"], orientation="h", error_x={"array": imp["Std"]},
                           marker={"color": imp["Importance"], "colorscale": [[0, "#C7D2FE"], [1, PALETTE["primary"]]]},
                           text=[f"{s:.1f}%" for s in imp["Share_%"]], textposition="outside"))
    fig.update_xaxes(title_text="Drop in test R² when the feature is shuffled (higher = more important)")
    return _style(fig, "Which factors influence the price most?", height=max(380, 34 * len(imp) + 120))


def fig_effect_curve(curve: pd.DataFrame, feature: str, title: str, xlabel: str):
    fig = go.Figure(go.Scatter(x=curve[feature], y=curve["Predicted_Price"] / 1e5, mode="lines+markers",
                               line={"color": PALETTE["primary"], "width": 3}, marker={"size": 7}))
    fig.update_xaxes(title_text=xlabel)
    fig.update_yaxes(title_text="Estimated average price (₹ lakh)")
    return _style(fig, title, height=400)


def fig_category_effect(curve: pd.DataFrame, feature: str, title: str):
    fig = go.Figure(go.Bar(x=curve[feature], y=curve["Predicted_Price"] / 1e5, marker_color=COLOR_SEQUENCE[: len(curve)],
                           text=[f"{v / 1e5:.2f}" for v in curve["Predicted_Price"]], textposition="outside"))
    fig.update_yaxes(title_text="Estimated average price (₹ lakh)")
    return _style(fig, title, height=400)


# --------------------------------------------------------------------------- #
# Insights computed from the data (no hard-coded numbers)
# --------------------------------------------------------------------------- #
def _strength(rho: float) -> str:
    """Describe the size of a correlation coefficient in words."""
    a = abs(rho)
    return "very weak" if a < 0.1 else "weak" if a < 0.3 else "moderate" if a < 0.6 else "strong"


def generate_insights(df: pd.DataFrame) -> list[dict[str, str]]:
    """Return a list of {icon, title, text} observations calculated from `df`."""
    insights: list[dict[str, str]] = []
    med, mean = df[PRICE].median(), df[PRICE].mean()
    insights.append({"icon": "💰", "title": "Typical price level",
                     "text": f"The median listing costs ₹ {med:.2f} lakh while the average is ₹ {mean:.2f} lakh. "
                             f"The average is higher because a small number of expensive premium cars pull it up (a right-skewed distribution)."})

    counts = df["Brand"].value_counts()
    top_brand, share = counts.index[0], 100 * counts.iloc[0] / len(df)
    big = counts[counts >= 50].index
    by_brand = df[df["Brand"].isin(big)].groupby("Brand")[PRICE].median().sort_values()
    insights.append({"icon": "🏷️", "title": "Brand patterns",
                     "text": f"{top_brand} is the most listed brand ({share:.0f}% of cars). Among brands with 50+ listings, "
                             f"{by_brand.index[-1]} has the highest median price (₹ {by_brand.iloc[-1]:.1f} lakh) and "
                             f"{by_brand.index[0]} the lowest (₹ {by_brand.iloc[0]:.1f} lakh)."})

    rho_age = df[["Vehicle_Age", PRICE]].corr(method="spearman").iloc[0, 1]
    young = df[df["Vehicle_Age"] <= 3][PRICE].median()
    old = df[df["Vehicle_Age"].between(8, 10)][PRICE].median()
    if np.isfinite(young) and np.isfinite(old) and young > 0:
        insights.append({"icon": "📉", "title": "Age lowers the price",
                         "text": f"Car age and price are negatively related (Spearman correlation {rho_age:.2f}). "
                                 f"Cars up to 3 years old have a median price of ₹ {young:.2f} lakh versus ₹ {old:.2f} lakh for "
                                 f"8-10-year-old cars - about {100 * (1 - old / young):.0f}% lower."})

    rho_km = df[["Km_Driven", PRICE]].corr(method="spearman").iloc[0, 1]
    rho_age_km = df[["Km_Driven", "Vehicle_Age"]].corr(method="spearman").iloc[0, 1]
    insights.append({"icon": "🛣️", "title": "Kilometres driven",
                     "text": f"Kilometres driven has a {_strength(rho_km)} relationship with price (correlation {rho_km:.2f}). "
                             f"It overlaps with car age (correlation between the two: {rho_age_km:.2f}), so part of the "
                             f"'more kilometres = lower price' pattern also reflects car age."})

    rho_power = df[["Max_Power_bhp", PRICE]].corr(method="spearman").iloc[0, 1]
    rho_engine = df[["Engine_cc", PRICE]].corr(method="spearman").iloc[0, 1]
    insights.append({"icon": "⚙️", "title": "Power and engine size",
                     "text": f"Maximum power (correlation {rho_power:.2f}) and engine size ({rho_engine:.2f}) both show a "
                             f"{_strength(min(rho_power, rho_engine))} positive relationship with price: "
                             f"more powerful cars tend to cost more."})

    fuel_med = df.groupby("Fuel_Type")[PRICE].median()
    fuel_engine = df.groupby("Fuel_Type")["Engine_cc"].median()
    if {"Diesel", "Petrol"} <= set(fuel_med.index):
        insights.append({"icon": "⛽", "title": "Fuel type",
                         "text": f"Diesel cars have a median price of ₹ {fuel_med['Diesel']:.2f} lakh versus ₹ {fuel_med['Petrol']:.2f} lakh for "
                                 f"petrol cars. Diesel cars in this data also have bigger engines (median {fuel_engine['Diesel']:.0f} cc vs "
                                 f"{fuel_engine['Petrol']:.0f} cc), so the fuel type and the car size are mixed together in this comparison."})

    trans_med = df.groupby("Transmission")[PRICE].median()
    if {"Automatic", "Manual"} <= set(trans_med.index):
        insights.append({"icon": "🕹️", "title": "Transmission",
                         "text": f"Automatic cars have a median price of ₹ {trans_med['Automatic']:.2f} lakh, about "
                                 f"{trans_med['Automatic'] / trans_med['Manual']:.1f}x the ₹ {trans_med['Manual']:.2f} lakh for manual cars."})

    seller_med = df.groupby("Seller_Type")[PRICE].median()
    seller_age = df.groupby("Seller_Type")["Vehicle_Age"].median()
    if {"Dealer", "Individual"} <= set(seller_med.index):
        insights.append({"icon": "🤝", "title": "Seller type",
                         "text": f"Dealer listings have a median of ₹ {seller_med['Dealer']:.2f} lakh versus ₹ {seller_med['Individual']:.2f} lakh "
                                 f"for individual sellers (median car age: {seller_age['Dealer']:.0f} years for dealers, "
                                 f"{seller_age['Individual']:.0f} years for individuals)."})
    return insights


# --------------------------------------------------------------------------- #
# Static report (Matplotlib + Seaborn) saved to assets/eda
# --------------------------------------------------------------------------- #
def run_eda_report(df: pd.DataFrame, out_dir: Path = EDA_ASSETS_DIR) -> list[Path]:
    """Create static EDA charts + a text summary. Returns the list of files written."""
    ensure_directories()
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette=COLOR_SEQUENCE, font_scale=1.0)
    saved: list[Path] = []

    def save(fig: plt.Figure, name: str) -> None:
        path = out_dir / f"{name}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        saved.append(path)

    top_brands = df["Brand"].value_counts().head(10).index
    sub = df[df["Brand"].isin(top_brands)]

    fig, ax = plt.subplots(figsize=(9, 5)); sns.countplot(data=sub, y="Brand", order=top_brands, ax=ax, color=PALETTE["primary"])
    ax.set_title("Car brand distribution (top 10)"); ax.set_xlabel("Number of cars"); save(fig, "01_brand_distribution")

    fig, ax = plt.subplots(figsize=(9, 5)); sns.histplot(df[PRICE], bins=60, kde=True, ax=ax, color=PALETTE["primary"])
    ax.set_title("Selling price distribution"); ax.set_xlabel(PRICE_LABEL); save(fig, "02_price_distribution")

    fig, ax = plt.subplots(figsize=(9, 5)); sns.histplot(np.log10(df[TARGET]), bins=60, kde=True, ax=ax, color=PALETTE["secondary"])
    ax.set_title("Selling price distribution after log10 transform"); ax.set_xlabel("log10(price in ₹)"); save(fig, "03_price_distribution_log")

    fig, ax = plt.subplots(figsize=(9, 5)); sns.countplot(data=df, x="Vehicle_Age", ax=ax, color=PALETTE["purple"])
    ax.set_title("Car age distribution"); ax.set_xlabel("Car age (years)"); ax.set_ylabel("Number of cars"); save(fig, "04_age_distribution")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df[df["Km_Driven"] <= df["Km_Driven"].quantile(0.99)]["Km_Driven"], bins=60, ax=ax, color=PALETTE["accent"])
    ax.set_title("Kilometres driven distribution (up to the 99th percentile)"); ax.set_xlabel("Kilometres driven"); save(fig, "05_km_distribution")

    fig, ax = plt.subplots(figsize=(9, 5)); sns.boxplot(data=df, x="Fuel_Type", y=PRICE, ax=ax, hue="Fuel_Type", legend=False)
    ax.set_yscale("log"); ax.set_title("Selling price by fuel type (log scale)"); ax.set_ylabel(PRICE_LABEL); save(fig, "06_fuel_comparison")

    fig, ax = plt.subplots(figsize=(9, 5)); sns.boxplot(data=df, x="Transmission", y=PRICE, ax=ax, hue="Transmission", legend=False)
    ax.set_yscale("log"); ax.set_title("Selling price by transmission (log scale)"); ax.set_ylabel(PRICE_LABEL); save(fig, "07_transmission_comparison")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(data=df.sample(min(len(df), 4000), random_state=1), x="Vehicle_Age", y=PRICE, alpha=0.35, ax=ax, color=PALETTE["primary"])
    ax.set_yscale("log"); ax.set_title("Selling price vs car age (log scale)"); ax.set_ylabel(PRICE_LABEL); save(fig, "08_price_vs_age")

    fig, ax = plt.subplots(figsize=(9, 5))
    clipped = df[df["Km_Driven"] <= df["Km_Driven"].quantile(0.99)]
    sns.scatterplot(data=clipped.sample(min(len(clipped), 4000), random_state=1), x="Km_Driven", y=PRICE, alpha=0.35, ax=ax, color=PALETTE["pink"])
    ax.set_yscale("log"); ax.set_title("Selling price vs kilometres driven (log scale)"); ax.set_ylabel(PRICE_LABEL); save(fig, "09_price_vs_km")

    order = sub.groupby("Brand")[PRICE].median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(11, 5)); sns.boxplot(data=sub, x="Brand", y=PRICE, order=order, ax=ax, hue="Brand", legend=False)
    ax.set_yscale("log"); ax.set_title("Brand-wise price comparison (top 10 brands, log scale)"); ax.set_ylabel(PRICE_LABEL)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right"); save(fig, "10_brand_price_comparison")

    fig, ax = plt.subplots(figsize=(9, 7))
    corr = df[NUMERIC_COLUMNS + [PRICE]].corr(method="spearman")
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation heatmap (Spearman)"); save(fig, "11_correlation_heatmap")

    cols = [PRICE, "Vehicle_Age", "Km_Driven", "Mileage_kmpl", "Engine_cc", "Max_Power_bhp"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col, color in zip(axes.ravel(), cols, COLOR_SEQUENCE):
        sns.boxplot(y=df[col], ax=ax, color=color); ax.set_title(LABELS.get(col, col)); ax.set_ylabel("")
    fig.suptitle("Outlier visualisation - box plots", fontsize=14); save(fig, "12_outlier_boxplots")

    fig, ax = plt.subplots(figsize=(9, 5))
    med = df.groupby("Vehicle_Age")[PRICE].median(); ax.plot(med.index, med.values, marker="o", color=PALETTE["primary"], lw=2.5)
    ax.set_title("Median selling price by car age"); ax.set_xlabel("Car age (years)"); ax.set_ylabel(PRICE_LABEL); save(fig, "13_median_price_by_age")

    # --- text summary ------------------------------------------------------
    lines = ["# EDA summary", "", f"Rows: {len(df):,} | Columns: {df.shape[1]}", "", "## Descriptive statistics", "",
             df[NUMERIC_COLUMNS + [TARGET]].describe().T.round(2).to_markdown() if _has_tabulate() else
             df[NUMERIC_COLUMNS + [TARGET]].describe().T.round(2).to_string(), "", "## Key observations", ""]
    lines += [f"- **{i['title']}** - {i['text']}" for i in generate_insights(df)]
    summary_path = out_dir / "eda_summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    saved.append(summary_path)
    logger.info("EDA report: %d files saved in %s", len(saved), out_dir)
    return saved


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    setup_logging()
    if not CLEAN_DATA_PATH.exists():
        raise SystemExit("Cleaned dataset not found. Run `python preprocessing.py` first.")
    files = run_eda_report(pd.read_csv(CLEAN_DATA_PATH))
    print(f"\nSaved {len(files)} files to {EDA_ASSETS_DIR}")
