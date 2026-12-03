"""
eda.py
======
Exploratory data analysis and model-result visualisation.

* ``fig_*`` functions return interactive **Plotly** figures (used by the
  Streamlit dashboard and exported as HTML).
* ``save_static_plots`` writes publication-style **Matplotlib/Seaborn** PNG
  files to ``assets/eda/``.
* ``compute_insights`` derives every number used on the Business Insights
  page directly from the data (nothing is hard-coded).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # no GUI needed; safe on every machine
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import seaborn as sns  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.model_selection import KFold, cross_val_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from utils import (EDA_DIR, EDA_INTERACTIVE_DIR, FEATURE_COLORS, FEATURES,
                   MODEL_COLORS, RANDOM_STATE, TARGET, TREE_MODELS,
                   ensure_dirs)

FONT = "Segoe UI, Inter, Arial, sans-serif"
sns.set_theme(style="whitegrid", font_scale=1.0)


# =========================================================================== #
# Helpers
# =========================================================================== #
def _style(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    """Apply the common look to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2D3436")),
        template="plotly_white", height=height,
        font=dict(family=FONT, size=13, color="#2D3436"),
        margin=dict(l=50, r=30, t=70, b=50),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


def _trend(x: pd.Series, y: pd.Series):
    """Least-squares line; returns x-values, y-values, slope, r."""
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(float(x.min()), float(x.max()), 50)
    return xs, slope * xs + intercept, float(slope), float(np.corrcoef(x, y)[0, 1])


def pred_columns(pred_df: pd.DataFrame) -> list[str]:
    """Model names present in a predictions DataFrame."""
    return [c.replace("Predicted_", "") for c in pred_df.columns
            if c.startswith("Predicted_")]


# =========================================================================== #
# Plotly figures
# =========================================================================== #
def fig_sales_distribution(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(df, x=TARGET, nbins=20, marginal="box",
                       color_discrete_sequence=[FEATURE_COLORS["Sales"]])
    fig.update_traces(opacity=0.85)
    fig.update_xaxes(title="Sales (sales units)")
    return _style(fig, "Distribution of Sales")


def fig_feature_scatter(df: pd.DataFrame, feature: str) -> go.Figure:
    xs, ys, slope, r = _trend(df[feature], df[TARGET])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df[feature], y=df[TARGET], mode="markers", name="Markets",
        marker=dict(color=FEATURE_COLORS[feature], size=8, opacity=0.7,
                    line=dict(width=0.5, color="white"))))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="Linear trend",
                             line=dict(color="#2D3436", width=2, dash="dash")))
    fig.update_xaxes(title=f"{feature} advertising budget (budget units)")
    fig.update_yaxes(title="Sales (sales units)")
    return _style(fig, f"{feature} vs Sales  (correlation r = {r:.3f}, "
                       f"slope = {slope:.4f})")


def fig_all_scatters(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True,
                        subplot_titles=[f"{f} vs Sales" for f in FEATURES])
    for i, feat in enumerate(FEATURES, start=1):
        xs, ys, _, r = _trend(df[feat], df[TARGET])
        fig.add_trace(go.Scatter(
            x=df[feat], y=df[TARGET], mode="markers", showlegend=False,
            marker=dict(color=FEATURE_COLORS[feat], size=7, opacity=0.65)),
            row=1, col=i)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", showlegend=False,
                                 line=dict(color="#2D3436", dash="dash")),
                      row=1, col=i)
        fig.update_xaxes(title_text=f"{feat} (r={r:.2f})", row=1, col=i)
    fig.update_yaxes(title_text="Sales", row=1, col=1)
    return _style(fig, "Feature-wise relationship with Sales", height=380)


def fig_budget_comparison(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, column_widths=[0.4, 0.6],
                        subplot_titles=("Average budget per market",
                                        "Budget spread by channel"))
    means = df[FEATURES].mean()
    fig.add_trace(go.Bar(x=FEATURES, y=means.values, showlegend=False,
                         marker_color=[FEATURE_COLORS[f] for f in FEATURES],
                         text=[f"{v:.1f}" for v in means.values],
                         textposition="outside"), row=1, col=1)
    for feat in FEATURES:
        fig.add_trace(go.Box(y=df[feat], name=feat, showlegend=False,
                             marker_color=FEATURE_COLORS[feat]), row=1, col=2)
    fig.update_yaxes(title_text="Budget units", row=1, col=1)
    return _style(fig, "Advertising budget comparison", height=420)


def fig_budget_levels(df: pd.DataFrame) -> go.Figure:
    """Mean sales within each budget quartile of every channel."""
    rows = []
    for feat in FEATURES:
        bins = pd.qcut(df[feat], 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"],
                       duplicates="drop")
        grouped = df.groupby(bins, observed=True)[TARGET].mean()
        for level, val in grouped.items():
            rows.append({"Channel": feat, "Budget quartile": str(level),
                         "Mean Sales": float(val)})
    data = pd.DataFrame(rows)
    fig = px.bar(data, x="Budget quartile", y="Mean Sales", color="Channel",
                 barmode="group", color_discrete_map=FEATURE_COLORS)
    fig.update_yaxes(title="Average sales (sales units)")
    return _style(fig, "Average Sales by budget level of each channel")


def fig_correlation(df: pd.DataFrame) -> go.Figure:
    corr = df[FEATURES + [TARGET]].corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                    zmin=-1, zmax=1, aspect="auto")
    return _style(fig, "Correlation heatmap (Pearson)", height=440)


def fig_pairplot(df: pd.DataFrame) -> go.Figure:
    fig = px.scatter_matrix(df, dimensions=FEATURES + [TARGET], color=TARGET,
                            color_continuous_scale="Viridis", opacity=0.7)
    fig.update_traces(diagonal_visible=True, marker=dict(size=5))
    return _style(fig, "Pair plot of all variables", height=620)


def fig_actual_vs_predicted(pred_df: pd.DataFrame, model: str) -> go.Figure:
    actual = pred_df[f"Actual_{TARGET}"]
    pred = pred_df[f"Predicted_{model}"]
    lo, hi = float(min(actual.min(), pred.min())), float(max(actual.max(), pred.max()))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=actual, y=pred, mode="markers", name="Test samples",
                             marker=dict(color=MODEL_COLORS.get(model, "#6C5CE7"),
                                         size=10, opacity=0.8,
                                         line=dict(width=1, color="white"))))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                             name="Perfect prediction",
                             line=dict(color="#2D3436", dash="dash")))
    fig.update_xaxes(title="Actual Sales")
    fig.update_yaxes(title="Predicted Sales")
    return _style(fig, f"Actual vs Predicted Sales - {model}")


def fig_residuals(pred_df: pd.DataFrame, model: str) -> go.Figure:
    actual = pred_df[f"Actual_{TARGET}"]
    pred = pred_df[f"Predicted_{model}"]
    resid = actual - pred
    color = MODEL_COLORS.get(model, "#6C5CE7")
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Residuals vs Predicted",
                                        "Residual distribution"))
    fig.add_trace(go.Scatter(x=pred, y=resid, mode="markers", showlegend=False,
                             marker=dict(color=color, size=9, opacity=0.8)),
                  row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="#2D3436", row=1, col=1)
    fig.add_trace(go.Histogram(x=resid, nbinsx=12, showlegend=False,
                               marker_color=color, opacity=0.85), row=1, col=2)
    fig.update_xaxes(title_text="Predicted Sales", row=1, col=1)
    fig.update_yaxes(title_text="Residual (actual - predicted)", row=1, col=1)
    fig.update_xaxes(title_text="Residual", row=1, col=2)
    return _style(fig, f"Residual analysis - {model}", height=400)


def fig_model_metrics(results: pd.DataFrame) -> go.Figure:
    metrics = ["MAE", "MSE", "RMSE", "R2"]
    fig = make_subplots(rows=2, cols=2, subplot_titles=[
        "MAE (lower is better)", "MSE (lower is better)",
        "RMSE (lower is better)", "R2 (higher is better)"],
        vertical_spacing=0.18)
    for i, metric in enumerate(metrics):
        r, c = divmod(i, 2)
        colors = [MODEL_COLORS[m] for m in results["Model"]]
        borders = ["#2D3436" if b else "rgba(0,0,0,0)" for b in results["Best"]]
        fig.add_trace(go.Bar(
            x=results["Model"], y=results[metric], showlegend=False,
            marker=dict(color=colors, line=dict(color=borders, width=3)),
            text=[f"{v:.3f}" for v in results[metric]], textposition="outside"),
            row=r + 1, col=c + 1)
        fig.update_xaxes(showticklabels=False, row=r + 1, col=c + 1)
    for model, color in MODEL_COLORS.items():  # legend entries
        fig.add_trace(go.Bar(x=[None], y=[None], name=model,
                             marker_color=color))
    return _style(fig, "Model performance on the test set (dark outline = best)",
                  height=620)


def fig_feature_importance(fi: pd.DataFrame, model: str,
                           kind: str = "impurity") -> go.Figure:
    data = fi[(fi["Model"] == model) & (fi["Type"] == kind)]
    data = data.sort_values("Importance")
    fig = go.Figure(go.Bar(
        x=data["Importance"], y=data["Feature"], orientation="h",
        marker_color=[FEATURE_COLORS[f] for f in data["Feature"]],
        text=[f"{v:.3f}" for v in data["Importance"]], textposition="outside"))
    label = ("Impurity-based importance" if kind == "impurity"
             else "Permutation importance (increase in test RMSE)")
    fig.update_xaxes(title=label)
    return _style(fig, f"Feature importance - {model}", height=320)


def fig_whatif(model_pipeline, tv: float, radio: float, newspaper: float,
               step: float = 10.0) -> tuple[go.Figure, dict]:
    """Change in predicted sales when ONE budget is raised by ``step`` units.

    Uses the trained model itself, so the numbers are genuine model output.
    """
    base_vec = {"TV": tv, "Radio": radio, "Newspaper": newspaper}
    base = float(model_pipeline.predict(pd.DataFrame([base_vec]))[0])
    deltas = {}
    for feat in FEATURES:
        changed = dict(base_vec)
        changed[feat] += step
        deltas[feat] = float(model_pipeline.predict(pd.DataFrame([changed]))[0]) - base
    fig = go.Figure(go.Bar(
        x=list(deltas.keys()), y=list(deltas.values()),
        marker_color=[FEATURE_COLORS[f] for f in deltas],
        text=[f"{v:+.3f}" for v in deltas.values()], textposition="outside"))
    fig.update_yaxes(title=f"Change in predicted sales (+{step:g} budget units)")
    return _style(fig, "What-if: effect of increasing one budget", height=330), deltas


# =========================================================================== #
# Insights (all derived from data)
# =========================================================================== #
def compute_insights(df: pd.DataFrame) -> dict:
    """Compute descriptive, data-driven statistics for the insights page."""
    corr = df[FEATURES + [TARGET]].corr()[TARGET].drop(TARGET)
    slopes = {f: float(np.polyfit(df[f], df[TARGET], 1)[0]) for f in FEATURES}

    scaled = StandardScaler().fit_transform(df[FEATURES])
    ols = LinearRegression().fit(scaled, df[TARGET])
    std_coef = {f: float(c) for f, c in zip(FEATURES, ols.coef_)}
    ols_raw = LinearRegression().fit(df[FEATURES], df[TARGET])
    raw_coef = {f: float(c) for f, c in zip(FEATURES, ols_raw.coef_)}

    # Does a TV x Radio interaction term help? (5-fold CV R2, descriptive)
    cv = KFold(5, shuffle=True, random_state=RANDOM_STATE)
    base_r2 = float(cross_val_score(LinearRegression(), df[FEATURES],
                                    df[TARGET], cv=cv, scoring="r2").mean())
    with_inter = df[FEATURES].copy()
    with_inter["TV_x_Radio"] = df["TV"] * df["Radio"]
    inter_r2 = float(cross_val_score(LinearRegression(), with_inter, df[TARGET],
                                     cv=cv, scoring="r2").mean())

    means = df[FEATURES].mean()
    return {
        "correlation_with_sales": {f: float(corr[f]) for f in FEATURES},
        "strongest_channel": str(corr.abs().idxmax()),
        "weakest_channel": str(corr.abs().idxmin()),
        "simple_slope": slopes,
        "standardized_coefficients": std_coef,
        "raw_coefficients": raw_coef,
        "multiple_regression_r2_full_data": float(ols_raw.score(df[FEATURES], df[TARGET])),
        "cv_r2_additive": base_r2,
        "cv_r2_with_tv_radio_interaction": inter_r2,
        "mean_budget": {f: float(means[f]) for f in FEATURES},
        "budget_share_pct": {f: float(means[f] / means.sum() * 100) for f in FEATURES},
        "mean_sales": float(df[TARGET].mean()),
        "median_sales": float(df[TARGET].median()),
        "n_rows": int(len(df)),
    }


# =========================================================================== #
# Static Matplotlib plots  (assets/eda/*.png)
# =========================================================================== #
def _save(fig, name: str) -> str:
    path = EDA_DIR / name
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)


def save_static_plots(df: pd.DataFrame, results: pd.DataFrame,
                      pred_df: pd.DataFrame, fi: pd.DataFrame,
                      best_name: str) -> list[str]:
    """Create all PNG figures and return their paths."""
    ensure_dirs()
    saved = []
    pal = FEATURE_COLORS

    # 01 sales distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(df[TARGET], bins=20, kde=True, color=pal["Sales"], ax=ax)
    ax.set(title="Distribution of Sales", xlabel="Sales (sales units)")
    saved.append(_save(fig, "01_sales_distribution.png"))

    # 02-04 feature vs sales
    for i, feat in enumerate(FEATURES, start=2):
        fig, ax = plt.subplots(figsize=(8, 4.8))
        sns.regplot(data=df, x=feat, y=TARGET, ax=ax,
                    scatter_kws=dict(color=pal[feat], alpha=0.7, s=40),
                    line_kws=dict(color="#2D3436"))
        r = df[feat].corr(df[TARGET])
        ax.set(title=f"{feat} advertising vs Sales (r = {r:.3f})",
               xlabel=f"{feat} budget (budget units)", ylabel="Sales (sales units)")
        saved.append(_save(fig, f"0{i}_{feat.lower()}_vs_sales.png"))

    # 05 budget comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    means = df[FEATURES].mean()
    axes[0].bar(FEATURES, means.values, color=[pal[f] for f in FEATURES])
    axes[0].set(title="Average budget per market", ylabel="Budget units")
    sns.boxplot(data=df[FEATURES], palette=[pal[f] for f in FEATURES], ax=axes[1])
    axes[1].set(title="Budget spread (outliers shown as points)")
    saved.append(_save(fig, "05_budget_comparison.png"))

    # 06 heatmap
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(df[FEATURES + [TARGET]].corr(), annot=True, fmt=".2f",
                cmap="RdBu_r", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Correlation heatmap")
    saved.append(_save(fig, "06_correlation_heatmap.png"))

    # 07 pair plot
    grid = sns.pairplot(df, diag_kind="kde", plot_kws=dict(alpha=0.6, s=25))
    grid.figure.suptitle("Pair plot", y=1.02)
    saved.append(_save(grid.figure, "07_pairplot.png"))

    # 08 feature-wise relationships
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), sharey=True)
    for ax, feat in zip(axes, FEATURES):
        sns.regplot(data=df, x=feat, y=TARGET, ax=ax,
                    scatter_kws=dict(color=pal[feat], alpha=0.65, s=30),
                    line_kws=dict(color="#2D3436"))
        ax.set_title(f"{feat} (r = {df[feat].corr(df[TARGET]):.2f})")
    saved.append(_save(fig, "08_feature_relationships.png"))

    # 09 actual vs predicted (best model)
    actual = pred_df[f"Actual_{TARGET}"]
    pred = pred_df[f"Predicted_{best_name}"]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(actual, pred, color=MODEL_COLORS[best_name], s=60, alpha=0.8,
               edgecolor="white")
    lim = [min(actual.min(), pred.min()), max(actual.max(), pred.max())]
    ax.plot(lim, lim, "--", color="#2D3436", label="Perfect prediction")
    ax.set(title=f"Actual vs Predicted - {best_name}", xlabel="Actual Sales",
           ylabel="Predicted Sales")
    ax.legend()
    saved.append(_save(fig, "09_actual_vs_predicted_best_model.png"))

    # 10 residuals (best model)
    resid = actual - pred
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(pred, resid, color=MODEL_COLORS[best_name], s=50, alpha=0.8)
    axes[0].axhline(0, ls="--", color="#2D3436")
    axes[0].set(title="Residuals vs Predicted", xlabel="Predicted Sales",
                ylabel="Residual")
    sns.histplot(resid, bins=12, kde=True, color=MODEL_COLORS[best_name], ax=axes[1])
    axes[1].set(title="Residual distribution", xlabel="Residual")
    fig.suptitle(f"Residual analysis - {best_name}")
    saved.append(_save(fig, "10_residual_analysis_best_model.png"))

    # 11 model comparison
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.5))
    short = {m: m.replace(" Regressor", "").replace(" Regression", "\nRegression")
             for m in results["Model"]}
    for ax, metric in zip(axes, ["MAE", "MSE", "RMSE", "R2"]):
        ax.bar([short[m] for m in results["Model"]], results[metric],
               color=[MODEL_COLORS[m] for m in results["Model"]])
        for j, v in enumerate(results[metric]):
            ax.text(j, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_title(metric)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Model comparison on the test set")
    saved.append(_save(fig, "11_model_comparison.png"))

    # 12 feature importance (tree-based)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharex=True)
    for ax, model in zip(axes, TREE_MODELS):
        d = fi[(fi["Model"] == model) & (fi["Type"] == "impurity")]
        ax.barh(d["Feature"], d["Importance"], color=[pal[f] for f in d["Feature"]])
        ax.set_title(model, fontsize=10)
    fig.suptitle("Feature importance of tree-based models")
    saved.append(_save(fig, "12_feature_importance_tree_models.png"))

    # 13 actual vs predicted, all models
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, model in zip(axes.ravel(), pred_columns(pred_df)):
        p = pred_df[f"Predicted_{model}"]
        ax.scatter(actual, p, color=MODEL_COLORS[model], alpha=0.8, edgecolor="white")
        ax.plot(lim, lim, "--", color="#2D3436")
        ax.set(title=model, xlabel="Actual", ylabel="Predicted")
    fig.suptitle("Actual vs Predicted - all models")
    saved.append(_save(fig, "13_actual_vs_predicted_all_models.png"))

    return saved


def save_interactive_plots(df: pd.DataFrame, results: pd.DataFrame,
                           pred_df: pd.DataFrame, fi: pd.DataFrame,
                           best_name: str) -> list[str]:
    """Export the main Plotly figures as standalone HTML (needs internet
    to load plotly.js from a CDN when opened)."""
    ensure_dirs()
    figures = {
        "sales_distribution": fig_sales_distribution(df),
        "feature_relationships": fig_all_scatters(df),
        "budget_comparison": fig_budget_comparison(df),
        "budget_levels": fig_budget_levels(df),
        "correlation_heatmap": fig_correlation(df),
        "pairplot": fig_pairplot(df),
        "actual_vs_predicted_best": fig_actual_vs_predicted(pred_df, best_name),
        "residuals_best": fig_residuals(pred_df, best_name),
        "model_comparison": fig_model_metrics(results),
    }
    paths = []
    for name, fig in figures.items():
        path = EDA_INTERACTIVE_DIR / f"{name}.html"
        fig.write_html(str(path), include_plotlyjs="cdn")
        paths.append(str(path))
    return paths
