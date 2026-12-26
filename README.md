# House Price Prediction Using Linear Regression

Interactive web showcase built for the **Machine Learning Internship at Prodigy Infotech**.

## Features
- **Live Browser-Side OLS Multiple Linear Regression** ($\beta = (X^TX)^{-1}X^Ty$) — no backend required
- **Interactive House Price Predictor** with Square Footage slider, Bedroom/Bathroom steppers, quick presets, and live Feature Contribution Breakdown
- **Train / Test Split Explorer** (`60/40` to `90/10`) + **Re-Shuffle Split** recomputing R², MAE, MSE, and RMSE live
- **CSV Upload Support** — upload your own housing dataset (`.csv` with columns matching `sqft/area`, `bedrooms`, `bathrooms`, `price`) to train on real internship data
- **Interactive SVG Charts** — Actual vs. Predicted scatter plot, Square Footage Regression Trend, and Residual Plot with hover tooltips
- **Dataset Explorer** — filter Train/Test rows and add custom houses to watch the regression model retrain live
- **Interactive 10-Step ML Pipeline** + copyable Python / Scikit-learn reference code

## How to Run Locally
No `npm install` or build step needed:
1. Extract the `.zip` archive.
2. Double-click `index.html` to open it in any browser (or serve with VS Code Live Server / `python -m http.server 8081`).

> **Note:** The default 40-row dataset bundled inside `app.js` is an **illustrative sample dataset** so the live regression engine works immediately offline. Upload your Prodigy Infotech CSV in the studio to evaluate your exact dataset.
