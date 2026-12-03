# 📈 Sales Prediction Using Machine Learning

**An Interactive Data Analytics and Predictive Modeling System for Advertising-Based Sales Forecasting**

**Author:** Ankita Gupta  |  **Internship:** OASIS INFOBYTE Data Science Internship (Task 3)

---

## Project Overview
This project downloads a real public advertising data set, cleans and explores it, trains and compares four regression models, and serves the best one through a modern multi-page **Streamlit** dashboard where you can enter TV, Radio and Newspaper budgets and get a sales estimate.

## Problem Statement
Given the advertising budget spent on TV, Radio and Newspaper in a market, estimate the resulting sales and understand which channel is most strongly associated with sales.

## Objectives
- Automatically collect a genuine public data set (no manual download, no API key)
- Clean, validate and explore the data
- Train Linear Regression, Decision Tree, Random Forest and Gradient Boosting models
- Compare them fairly (same split, MAE / MSE / RMSE / R²) and select the best automatically
- Provide an interactive, validated prediction interface and data-driven business insights

## Dataset Source
- **Data set:** *Advertising* (200 markets) from the book *An Introduction to Statistical Learning* (James, Witten, Hastie, Tibshirani)
- **Downloaded automatically from:** <https://raw.githubusercontent.com/nguyen-toan/ISLR/master/dataset/Advertising.csv>
- **Fallback mirrors** (identical data, verified): JWarmenhoven/ISLR-python, justmarkham/scikit-learn-videos, selva86/datasets on GitHub (all listed in `dataset/dataset_source.json`)
- No synthetic data is used. Check the original source for terms of reuse.

## Dataset Description
| Column | Meaning |
| --- | --- |
| TV | TV advertising budget (feature) |
| Radio | Radio advertising budget (feature) |
| Newspaper | Newspaper advertising budget (feature) |
| Sales | Sales (target) |

**Units:** the CSV contains only numbers and defines **no currency or unit**. Some tutorials describe the values as "in thousands", but the file itself does not say so. The project therefore uses neutral labels (*budget units*, *sales units*) and never shows a currency symbol.

## Tools and Technologies
Python · Pandas · NumPy · Matplotlib · Seaborn · Plotly · Scikit-learn · Streamlit · Joblib · ReportLab (PDF report)

## Machine Learning Algorithms
1. Linear Regression (with imputation + standard scaling)
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor

## Methodology
1. **Download** the data set with Python (`data_loader.py`) and record its source in `dataset/dataset_source.json`.
2. **Clean** (`preprocessing.py`): numeric conversion, missing values, duplicates, invalid (negative) values, IQR outlier analysis. Result in `dataset/cleaning_report.json`.
3. **Split** once: 80 % train (160 rows) / 20 % test (40 rows), `random_state=42`. The same split is used for every model.
4. **Avoid leakage:** imputation and scaling live inside scikit-learn Pipelines fitted on the training data only.
5. **Tune** the three non-linear models with a small grid search, 5-fold cross-validation, training data only.
6. **Evaluate** all models on the untouched test set: MAE, MSE, RMSE, R².
7. **Select** the model with the lowest test RMSE (ties broken by R²) and save it with Joblib.

## Project Architecture
```
download -> clean/validate -> split -> pipelines + tuning -> evaluate -> select best -> save
                                                                  |
                      EDA figures, RESULTS.md, PDF report <-------+------> Streamlit dashboard
```

## Folder Structure
```
Data-Science-Task-3-Sales-Prediction/
├── app.py              # Streamlit dashboard (7 pages)
├── data_loader.py      # automatic dataset download
├── preprocessing.py    # inspection, cleaning, validation, split
├── eda.py              # Plotly + Matplotlib figures, insights
├── model.py            # pipelines, training, evaluation, prediction
├── train.py            # runs the whole pipeline
├── report.py           # RESULTS.md + PDF report
├── utils.py            # paths and constants
├── test_app.py         # smoke test of every dashboard page
├── dataset/            # advertising.csv, advertising_cleaned.csv, dataset_source.json, cleaning_report.json
├── models/             # best_model.pkl, model_comparison.csv, test_predictions.csv, ...
├── assets/eda/         # PNG figures (+ interactive/ HTML figures)
├── reports/            # sales_prediction_report.pdf
├── screenshots/        # add your screenshots here
├── .streamlit/config.toml
├── README.md · RESULTS.md · requirements.txt · .gitignore
```

## Installation (Windows, VS Code)
1. Open VS Code → **File → Open Folder…** → choose `Data-Science-Task-3-Sales-Prediction`.
2. Open the terminal: **Terminal → New Terminal**. Make sure it is **Command Prompt** (use the `v` dropdown next to `+` → *Command Prompt*).
3. Confirm you are in the project folder (the prompt should end with `Data-Science-Task-3-Sales-Prediction>`). If not:
```cmd
cd /d D:\OIBSIP\Data-Science-Task-3-Sales-Prediction
```
4. Create and activate a virtual environment, then install the requirements:
```cmd
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
(If `python` is not found, try `py -m venv venv`.)

## How to Run
Train everything (downloads the data, trains four models, creates figures and reports, ~30–60 s):
```cmd
python train.py
```
Launch the dashboard:
```cmd
streamlit run app.py
```
Your browser opens at <http://localhost:8501>. The trained files are already included, and if anything is missing (or was created with another scikit-learn version) the app downloads the data and trains by itself on first start.

Optional smoke test: `python test_app.py`

## Dashboard Features
- **Home** – KPIs, overview, dataset summary, working navigation buttons
- **About Project** – problem, objectives, methodology, tools, applications, limitations, future scope
- **Dataset Explorer** – preview/filter, statistics, data types, missing-value report, cleaning summary, CSV downloads
- **Sales Analysis** – interactive Plotly charts with a sales filter, budget analysis, correlation, pair plot
- **Sales Prediction** – validated inputs, prominent result, explanation, what-if chart, prediction history + CSV download, batch CSV prediction
- **Model Comparison** – metrics table, charts, actual-vs-predicted, residuals, feature importance, selection rationale, CSV + PDF downloads
- **Business Insights** – strongest channel, relationship analysis, data-driven recommendations (all computed from the data)

## Model Evaluation Results
Actual results from `python train.py` (held-out test set of 40 rows; full details in [RESULTS.md](RESULTS.md)):

| Rank | Model | MAE | MSE | RMSE | R² |
| --- | --- | --- | --- | --- | --- |
| 1 | **Gradient Boosting Regressor** | 0.5241 | 0.4112 | 0.6413 | 0.9870 |
| 2 | Random Forest Regressor | 0.6203 | 0.5909 | 0.7687 | 0.9813 |
| 3 | Decision Tree Regressor | 1.1087 | 2.4710 | 1.5719 | 0.9217 |
| 4 | Linear Regression | 1.4608 | 3.1741 | 1.7816 | 0.8994 |

**Best model: Gradient Boosting Regressor.** Re-running `train.py` regenerates `RESULTS.md`; values may differ slightly on a different scikit-learn version. With only 40 test rows, close rankings are not conclusive.

## Screenshots
Add your own captures to the `screenshots/` folder (see `screenshots/README.md`):

![Home](screenshots/01_home.png)
![Prediction](screenshots/04_sales_prediction.png)
![Model comparison](screenshots/05_model_comparison.png)

## Applications
Marketing budget planning · channel-mix comparison · what-if analysis · teaching regression and model comparison.

## Limitations
- Only 200 rows and 3 features; the 40-row test set gives uncertain metrics.
- Predictions describe patterns in this data set and are **not guaranteed real-world sales forecasts**.
- Correlation does not imply causation.
- Tree-based models cannot extrapolate beyond the budgets seen in training.
- Hyper-parameter selection and model selection reuse a small data set, so results may be optimistic.

## Future Scope
Larger time-stamped data, extra features (price, season, promotions), prediction intervals, SHAP explanations, scheduled retraining.

---
Author: **Ankita Gupta** · OASIS INFOBYTE Data Science Internship
streamlit run app.py
