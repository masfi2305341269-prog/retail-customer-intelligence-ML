# E-Commerce Customer Intelligence System

An end-to-end machine learning web application built with **Streamlit** and **scikit-learn** that analyzes customer purchase history across four predictive intelligence modules:

1. **Churn Risk Prediction** (`best_churn_model.joblib`) — Classification pipeline (`SimpleImputer` -> `SelectKBest` -> `StandardScaler` -> `LogisticRegression`) estimating the probability that a customer will churn.
2. **Order Cancellation / Return Risk Prediction** (`best_return_model.joblib`) — Classification pipeline (`SimpleImputer` -> `SelectKBest` -> `StandardScaler` -> `LogisticRegression`) estimating the likelihood of future order cancellations.
3. **Next-90-Day Revenue Forecast** (`best_clv_model.joblib`) — Regression pipeline (`SimpleImputer` -> `SelectKBest` -> `HistGradientBoostingRegressor`) predicting log-revenue and converting via `expm1` into expected revenue over the next 90 days.
4. **Customer Segmentation** (`kmeans_segment_model.joblib` + `segment_scaler.joblib`) — Standardized K-Means clustering assigning customers into actionable behavioral segments (`VIP High-Value Active Customers`, `Regular / Moderate Customers`, `High Return-Risk / Inactive Buyers`, `Dormant / Churn-Prone Low Spenders`).

---

## Project Structure

```text
.
├── app.py                              # Streamlit web application
├── requirements.txt                    # Python package dependencies
├── .gitignore                          # Excludes venvs, datasets, secrets, and archives
├── README.md                           # Project documentation & deployment guide
└── saved_models/                       # Trained scikit-learn 1.6.1 model artifacts
    ├── best_churn_model.joblib
    ├── best_return_model.joblib
    ├── best_clv_model.joblib
    ├── kmeans_segment_model.joblib
    ├── segment_scaler.joblib
    └── model_metadata.joblib
```

---

## Input Features

The application collects 9 historical customer inputs and computes 2 derived ratios before applying training-time clipping bounds from `model_metadata.joblib`:

| Feature | Source | Description |
| :--- | :--- | :--- |
| `Recency` | User input | Days since last valid purchase |
| `Frequency` | User input | Number of valid purchase invoices (excluding cancelled) |
| `Monetary` | User input | Total historical purchase amount (original dataset currency) |
| `Total_Invoices` | User input | Total invoices including cancelled invoices |
| `Cancelled_Invoices` | User input | Number of cancelled or returned invoices |
| `Cancelled_Amount` | User input | Total value associated with cancelled invoices |
| `Unique_Products` | User input | Distinct products purchased |
| `Tenure_Days` | User input | Days between first and last recorded activity |
| `Items_Per_Order` | User input | Average quantity of items per valid purchase invoice |
| `Avg_Order_Value` | Derived | `Monetary / Frequency` (0.0 when `Frequency == 0`) |
| `Return_Rate` | Derived | `Cancelled_Invoices / Total_Invoices` (0.0 when `Total_Invoices == 0`) |

---

## Local Setup & Running

### Prerequisites

- **Python 3.11, 3.12, or 3.13** (required for prebuilt `scikit-learn==1.6.1` and `pandas==2.2.3` wheels and exact pickle compatibility with the trained `.joblib` models; Python 3.14+ is not supported by `scikit-learn==1.6.1`).

### Installation

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Run the App

```bash
streamlit run app.py
```

---

## Deploying to Streamlit Community Cloud

1. **Push the repository to GitHub**, verifying that:
   - `app.py`, `requirements.txt`, `README.md`, `.gitignore`, and all six files inside `saved_models/*.joblib` are included.
   - Raw customer datasets, `.venv/`, `.env`, and `saved_models.zip` are **not** committed (handled by `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your GitHub repository, branch, and set **Main file path** to `app.py`.
4. Open **Advanced settings** and set **Python version** to **3.11** (or **3.12** / **3.13**) to match the `scikit-learn==1.6.1` model artifacts.
5. Click **Deploy**.

---

## Notes & Disclaimer

- Monetary inputs and 90-day revenue predictions use the original currency unit of the training dataset.
- Model outputs are statistical estimates derived from historical transaction behavior and are not guarantees.
- The 90-day revenue figure forecasts spending in the next 90-day window rather than full customer lifetime value.
