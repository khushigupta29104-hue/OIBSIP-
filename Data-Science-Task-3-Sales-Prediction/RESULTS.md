# Results

> Generated automatically by `train.py` on 2026-12-03T09:35:35 (scikit-learn 1.9.1, Python 3.14.6).
> All numbers below were produced by actually training the models on the downloaded data set.

## Data
- Source: https://raw.githubusercontent.com/nguyen-toan/ISLR/master/dataset/Advertising.csv
- Rows after cleaning: 200 (removed: 0)
- Train / test split: 160 / 40 rows (test size 0.2, random_state 42)

## Model comparison (held-out test set)

| Rank | Model | MAE | MSE | RMSE | R2 | CV_RMSE_train | Train_R2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Gradient Boosting Regressor | 0.5241 | 0.4112 | 0.6413 | 0.9870 | 0.7706 | 0.9988 |
| 2 | Random Forest Regressor | 0.6203 | 0.5909 | 0.7687 | 0.9813 | 0.8877 | 0.9964 |
| 3 | Decision Tree Regressor | 1.1088 | 2.4710 | 1.5719 | 0.9217 | 1.4226 | 0.9943 |
| 4 | Linear Regression | 1.4608 | 3.1741 | 1.7816 | 0.8994 | 1.6758 | 0.8957 |

*MAE/MSE/RMSE: lower is better. R2: higher is better. `CV_RMSE_train` is the 5-fold cross-validated RMSE on the training split only. `Train_R2` is shown to reveal over-fitting.*

**Best model: Gradient Boosting Regressor** - selected by Lowest RMSE on the held-out test set (ties broken by highest R2).
Selected hyper-parameters: `{'learning_rate': 0.03, 'max_depth': 3, 'n_estimators': 300, 'subsample': 0.8}`

## Key findings
- Best model on the held-out test set: Gradient Boosting Regressor (RMSE 0.6413, MAE 0.5241, R2 0.9870).
- Strongest correlation with Sales: TV (r = 0.782).
- The test set contains only 40 rows, so metric differences between close models are not strongly conclusive.

| Channel | Correlation with Sales | Standardised regression coefficient |
| --- | --- | --- |
| TV | 0.782 | 3.919 |
| Radio | 0.576 | 2.792 |
| Newspaper | 0.228 | -0.023 |

- Linear model with a TV x Radio interaction term: 5-fold CV R2 = 0.9635 vs 0.8827 without it (descriptive check on the full data).

## Units
The original CSV file contains only numbers: it has no unit or currency metadata. Secondary descriptions of this classic 'Advertising' data set (for example tutorials based on the book 'An Introduction to Statistical Learning') describe the advertising budgets and sales as figures in thousands, but the file itself does not define a currency. For that reason this project uses neutral labels such as 'budget units' and 'sales units' and never shows a currency symbol.

## Caution
Predictions come from a model trained on a single, small (200-row) public data set. They describe patterns in that data only and must not be treated as guaranteed real-world sales forecasts.
Correlation does not imply causation.
