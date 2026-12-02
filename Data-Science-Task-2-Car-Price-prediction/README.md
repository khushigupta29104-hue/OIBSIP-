# 🚗 Car Price Prediction Using Machine Learning
### An Interactive Machine Learning-Based Used Car Price Estimation System

*Oasis Infobyte Data Science Internship project*

A complete end-to-end data science application: automatic dataset download → cleaning → EDA → feature engineering →
four regression models → evaluation → interpretation → a colourful, interactive **Streamlit** dashboard that predicts the
selling price of a used car.

---

## 1. Project overview
Used-car prices depend on many things at once (brand, age, usage, engine, fuel, gearbox ...). This project learns those
patterns from ~15,000 real CarDekho listings, compares four regression algorithms, picks the best one and exposes it
through a dashboard that a non-technical user can operate.

## 2. Problem statement
Buyers and sellers of used cars often do not know what a fair price is. Given the details of a car, estimate its
selling price in Indian Rupees and explain which factors matter most.

## 3. Objectives
1. Analyse used-car market data 2. Understand price factors 3. Clean and pre-process real-world data 4. Perform EDA
5. Engineer features 6. Train multiple regression models 7. Compare them with MAE, MSE, RMSE, R²
8. Identify the most important factors 9. Predict a price from user inputs 10. Present insights in an interactive dashboard

## 4. Dataset
| | |
|---|---|
| **Name** | CarDekho Used Car Data |
| **Content** | 15,411 raw used-car listings, 14 raw columns (15,231 rows after cleaning) |
| **Target** | `selling_price` - listed price in **Indian Rupees (INR)** |
| **Features** | brand, model (car name), vehicle age, kilometres driven, seller type, fuel type, transmission, mileage, engine (cc), max power (bhp), seats |
| **Kaggle (original)** | https://www.kaggle.com/datasets/manishkr1754/cardekho-used-car-data (author: Manish Kumar, `manishkr1754`) |
| **Data owner** | CarDekho.com - listings collected from the website |
| **Download source used by the code** | `raw.githubusercontent.com/manishkr1754/CarDekho_Used_Car_Price_Prediction/main/notebooks/data/cardekho_dataset.csv` (public GitHub mirror of the Kaggle file - no login, no API key) |

**Verification done while building this project:** the primary URL was downloaded and checked (15,411 rows, 14 columns,
all expected columns present, numeric price column). The prices are in INR - this is consistent with the data's
magnitude (₹40,000 to ₹3.95 crore) and CarDekho being an Indian site; the code and dashboard display ₹ throughout.

**Attribution & licence:** the data belongs to its original author/CarDekho. Please check the Kaggle page for the licence
before redistributing. It is used here for educational purposes only.

**Why this dataset?** The older, smaller CarDekho file (301 rows) has only model names without brands, includes motorcycles
and would be too small for reliable machine learning. This dataset has real brand/model columns and engine
specifications. It does **not** contain a manufacturing year (it gives the car's *age*), an owner count or the original
showroom price - the dashboard therefore asks for exactly the features the model uses.

**Download fallback strategy** (implemented in `data_loader.py`, the source used is stored in `dataset/dataset_source.json`):
1. GitHub raw URL (primary) → 2. jsDelivr CDN mirror of the same GitHub file → 3. a valid copy already at `dataset/car_data.csv`.
Every file is validated (columns, row count, numeric target) before use. If everything fails, a clear error with next steps
is shown - no fake or synthetic data is ever created.
> The primary URL was tested. The jsDelivr fallback could not be tested in the build environment (network allow-list), so it is untested.

## 5. Tools and technologies
Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Plotly · Streamlit · Joblib · Git/GitHub

## 6. Data preprocessing methodology
| Step | What is done |
|---|---|
| Inspection | shape, columns, dtypes, missing values (saved in `dataset/cleaning_report.json`) |
| Inconsistent categories | whitespace/case harmonised (e.g. `ISUZU` vs `Isuzu`; brand 32 → 31, model 121 → 120 distinct values) |
| Missing values | none were found in this file; the code removes rows without a price and the model pipeline imputes any missing features (median / most-frequent, fitted on training data only) |
| Duplicates | **167** duplicate rows removed |
| Validation | 2 rows with implausible kilometres (> 1,000,000) and 2 rows with 0 seats removed |
| Outliers | investigated with the 1.5×IQR rule; genuine expensive/powerful cars are **kept**; skew handled with log transforms |
| Scope rule | brands with < 5 listings (Bentley, Maserati, Ferrari, Mercedes-AMG, Rolls-Royce, Force - 9 rows) are excluded: a model cannot learn a brand from 1-4 examples and one such car dominated the test error. Change `MIN_BRAND_RECORDS` in `preprocessing.py` to alter this |
| Feature engineering | `Km_Per_Year = Km_Driven / max(age, 1)`; brand and model taken from the data; rare brands/models pooled by the encoder |
| Dropped columns | `Unnamed: 0` (row index) and `model` (redundant: `car_name` = brand + model in 100% of rows) |
| Encoding & scaling | one-hot encoding (rare categories pooled), median imputation, log1p + standard scaling for skewed numbers, standard scaling for others - all **inside the sklearn pipeline** so there is no data leakage |
| Target | models learn `log(price)`; predictions are converted back to rupees |

## 7. EDA summary
`python train.py` (or `python eda.py`) saves 13 static Seaborn/Matplotlib charts and `eda_summary.md` into `assets/eda/`;
the dashboard has the interactive versions. Observations (all computed from the data): price is strongly right-skewed
(median ≈ ₹5.6 lakh vs mean ≈ ₹7.7 lakh); price falls with age; kilometres have a weaker link to price than age because the
two overlap; power and engine size have the strongest positive relationships with price; automatic cars cost about twice as
much as manual cars in the raw medians (partly because they are larger/more powerful).

## 8. Machine-learning algorithms
Linear Regression · Decision Tree · Random Forest · Gradient Boosting - each in a
`TransformedTargetRegressor(Pipeline[preprocessing → model])`, tuned with a small grid and 3-fold cross-validation **on the training set only**.

## 9. Model evaluation methodology
80:20 train/test split, `random_state=42`. Metrics (MAE, MSE, RMSE, R²) are computed on the held-out test set. The best
model is the one with the lowest test RMSE. Permutation importance (on the test set) measures which features matter.
Because of the 80:20 selection, the test score is slightly optimistic for the winner - the cross-validated R² is reported alongside.

**Results from the reference run** (generated by `train.py`; also written to `RESULTS.md` - your numbers should be the same or very close):

| Model | MAE (₹) | RMSE (₹) | R² | CV R² |
|---|---:|---:|---:|---:|
| **Gradient Boosting (best)** | 93,557 | 221,403 | 0.927 | 0.938 |
| Random Forest | 100,248 | 246,023 | 0.910 | 0.930 |
| Linear Regression | 112,586 | 278,493 | 0.885 | 0.887 |
| Decision Tree | 114,640 | 298,134 | 0.868 | 0.894 |

Top factors: maximum power (≈54% share), car age (≈21%), engine size (≈8%), transmission (≈5%), kilometres driven (≈3%).
Random Forest and Decision Tree fit the training data much more closely than the test data (Train R² ≈ 0.99 vs test R² ≈ 0.87-0.91) - a sign of over-fitting.

## 10. Dashboard features
Sidebar navigation with seven pages:
**Home** (metric cards, charts, live insights) · **About Project** (13-section project guide) · **Dataset Explorer**
(filters, preview, dtypes, missing values, statistics, cleaning report, CSV download) · **Exploratory Analysis** (11 interactive chart types with options and filters) ·
**Model Performance** (all models, metrics, comparison chart, actual-vs-predicted, residuals, feature importance, error by price band) ·
**Price Prediction** (validated form, big price card, likely range, what-if scenarios, similar real listings) ·
**Project Insights** (factors, age/kilometre/fuel/transmission effects, brand trends, best algorithm).
Every number comes from the real data and the real trained models.

## 11. Project structure
```
Car_Price_Prediction/
├── app.py              # Streamlit dashboard
├── train.py            # runs the whole pipeline (download → clean → EDA → train → save)
├── data_loader.py      # automatic download, validation, fallbacks
├── preprocessing.py    # cleaning, feature engineering, sklearn preprocessing pipeline, input validation
├── eda.py              # Plotly/Seaborn charts + computed insights
├── model.py            # models, evaluation, importance, save/load, predict
├── utils.py            # paths, constants, formatting
├── requirements.txt
├── README.md
├── dataset/            # car_data.csv (+ cleaned CSV, source & cleaning reports created by the scripts)
├── models/             # best_model.pkl, model_comparison.pkl (created by train.py)
├── assets/eda/         # static EDA charts (created by train.py)
└── screenshots/        # add your dashboard screenshots here
```

## 12. Installation & execution (Windows, VS Code)
Open the project folder in VS Code → **Terminal → New Terminal** (PowerShell). Python 3.9+ is required.

```powershell
# 1. create the virtual environment
python -m venv venv

# 2. activate it   (if PowerShell blocks scripts, run once:  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass)
.\venv\Scripts\Activate.ps1
#    Command Prompt (cmd) instead:  venv\Scripts\activate.bat

# 3. install the requirements
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. download the dataset automatically (saved to dataset\car_data.csv)
python data_loader.py

# 5. run data cleaning / preprocessing (creates dataset\car_data_cleaned.csv + cleaning_report.json)
python preprocessing.py

# 6. train the models (about 2-4 minutes; also does steps 4-5 if needed and saves the EDA charts)
python train.py

# 7. launch the dashboard
streamlit run app.py
```
Optional: `python eda.py` (EDA charts only), `python train.py --fast` (quick smoke test), `python data_loader.py --force` (re-download).
If you open the dashboard before training, it offers a button that downloads the data and trains the models for you.

## 13. Testing
Built and tested on Linux with Python 3.12, scikit-learn 1.9, pandas 3.0 and Streamlit 1.68: dataset download, cleaning, EDA,
training of all four models, saving/loading, validated predictions, error handling (bad input, failed download, missing model files),
and all seven dashboard pages (via Streamlit's headless test runner). It has **not** been run on Windows by the author of this
code - the code uses only portable paths (`pathlib`) and UTF-8 output, but please tell me if anything fails on your machine.

## 14. Screenshots
Add screenshots of the dashboard pages to `screenshots/` and show them here:

| Home | Prediction |
|---|---|
| ![Home](screenshots/01_home.png) | ![Prediction](screenshots/06_prediction.png) |

## 15. Limitations
Asking prices, not final sale prices · a snapshot of the market at collection time (not today's prices) · India only ·
no condition, location, variant or owner-count information · ultra-luxury brands excluded · weaker accuracy for expensive cars ·
feature importance shows association, not causation · estimates are not official valuations.

## 16. Future scope
Fresh dated data and price trends · condition/location/variant/owner features · XGBoost/LightGBM and SHAP ·
prediction intervals (quantile regression) · public deployment (Streamlit Community Cloud) or a REST API · "is this listing fairly priced?" checker.

## 17. Submission to GitHub
```powershell
git init
git add .
git commit -m "Car Price Prediction - Oasis Infobyte Data Science Internship"
git branch -M main
git remote add origin https://github.com/<your-username>/Car_Price_Prediction.git
git push -u origin main
```
(`models/*.pkl` is git-ignored because it depends on your scikit-learn version; anyone can recreate it with `python train.py`.)
for run the program-
python -m streamlit run app.py
