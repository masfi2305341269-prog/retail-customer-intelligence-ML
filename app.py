import html
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

st.set_page_config(
    page_title="Retail Customer Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg-primary: #090d16;
    --bg-card: rgba(17, 24, 39, 0.82);
    --bg-card-hover: rgba(23, 33, 52, 0.92);
    --border-subtle: rgba(148, 163, 184, 0.16);
    --border-accent: rgba(99, 102, 241, 0.45);
    --text-primary: #f8fafc;
    --text-secondary: #94a3b8;
    --accent-indigo: #6366f1;
    --accent-cyan: #38bdf8;
    --status-good: #10b981;
    --status-warn: #f59e0b;
    --status-risk: #ef4444;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.stApp {
    background:
        radial-gradient(900px 420px at 12% -5%, rgba(99, 102, 241, 0.16), transparent 60%),
        radial-gradient(700px 380px at 88% 0%, rgba(56, 189, 248, 0.11), transparent 55%),
        #090d16;
    color: var(--text-primary);
}

.block-container {
    max-width: 1260px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Hero Header */
.hero-shell {
    position: relative;
    padding: 1.85rem 2rem;
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(17, 24, 39, 0.94) 0%, rgba(15, 23, 42, 0.86) 100%);
    border: 1px solid rgba(148, 163, 184, 0.18);
    box-shadow: 0 20px 45px -24px rgba(0, 0, 0, 0.75), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    margin-bottom: 1.5rem;
    overflow: hidden;
}

.hero-shell::after {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: linear-gradient(90deg, #6366f1, #38bdf8, #10b981);
    opacity: 0.85;
}

.hero-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.85rem;
}

.brand-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    background: rgba(99, 102, 241, 0.14);
    border: 1px solid rgba(99, 102, 241, 0.35);
    color: #c7d2fe;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

.brand-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #38bdf8;
    box-shadow: 0 0 8px #38bdf8;
}

.meta-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}

.meta-pill {
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    background: rgba(30, 41, 59, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.18);
    color: #cbd5e1;
    font-size: 0.74rem;
    font-weight: 500;
}

.hero-title {
    margin: 0;
    font-size: clamp(1.55rem, 2.8vw, 2.2rem);
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.18;
    background: linear-gradient(95deg, #ffffff 0%, #e2e8f0 55%, #93c5fd 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    margin: 0.55rem 0 0 0;
    color: #94a3b8;
    font-size: 0.98rem;
    line-height: 1.55;
    max-width: 780px;
}

/* Section Headers */
.section-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    margin: 0.35rem 0 0.85rem 0;
}

.section-heading {
    font-size: 1.08rem;
    font-weight: 700;
    color: #f1f5f9;
    letter-spacing: -0.01em;
    margin: 0;
}

.currency-note {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.32rem 0.75rem;
    border-radius: 8px;
    background: rgba(30, 41, 59, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.16);
    color: #94a3b8;
    font-size: 0.78rem;
}

/* Input Cards (Streamlit bordered containers inside form) */
div[data-testid="stForm"] {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
}

div[data-testid="stForm"] div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle) !important;
    border-radius: 14px !important;
    padding: 0.35rem 0.45rem 0.6rem 0.45rem;
    transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease;
    box-shadow: 0 10px 28px -20px rgba(0, 0, 0, 0.8);
}

div[data-testid="stForm"] div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: var(--border-accent) !important;
    box-shadow: 0 14px 32px -18px rgba(99, 102, 241, 0.28);
}

.card-header {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    padding-bottom: 0.55rem;
    margin-bottom: 0.65rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
}

.card-step {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 24px;
    border-radius: 7px;
    background: rgba(99, 102, 241, 0.18);
    border: 1px solid rgba(99, 102, 241, 0.38);
    color: #c7d2fe;
    font-size: 0.74rem;
    font-weight: 700;
    flex-shrink: 0;
}

.card-title {
    font-size: 0.94rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0;
}

.card-desc {
    font-size: 0.77rem;
    color: #94a3b8;
    margin: 0.1rem 0 0 0;
}

/* Primary & Secondary Form Submit Buttons */
div[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] {
    background: linear-gradient(135deg, #6366f1 0%, #4f46e5 55%, #0284c7 100%) !important;
    border: 1px solid rgba(129, 140, 248, 0.5) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    font-size: 0.96rem !important;
    min-height: 48px !important;
    border-radius: 12px !important;
    box-shadow: 0 10px 26px -10px rgba(99, 102, 241, 0.7) !important;
    transition: transform 0.15s ease, box-shadow 0.2s ease, filter 0.2s ease !important;
}

div[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"]:hover {
    transform: translateY(-1px);
    filter: brightness(1.08);
    box-shadow: 0 14px 30px -10px rgba(56, 189, 248, 0.65) !important;
}

div[data-testid="stFormSubmitButton"] > button[kind="secondaryFormSubmit"] {
    background: rgba(30, 41, 59, 0.72) !important;
    border: 1px solid rgba(148, 163, 184, 0.25) !important;
    color: #cbd5e1 !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    min-height: 48px !important;
    border-radius: 12px !important;
    transition: border-color 0.2s ease, background 0.2s ease !important;
}

div[data-testid="stFormSubmitButton"] > button[kind="secondaryFormSubmit"]:hover {
    border-color: rgba(148, 163, 184, 0.48) !important;
    background: rgba(51, 65, 85, 0.78) !important;
}

/* KPI Cards */
.kpi-card {
    background: linear-gradient(180deg, rgba(17, 24, 39, 0.92) 0%, rgba(13, 19, 32, 0.92) 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1.05rem 1.15rem;
    min-height: 158px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 12px 30px -22px rgba(0, 0, 0, 0.85);
    transition: border-color 0.2s ease, transform 0.2s ease;
    margin-bottom: 0.5rem;
}

.kpi-card:hover {
    border-color: rgba(99, 102, 241, 0.42);
    transform: translateY(-2px);
}

.kpi-label {
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #94a3b8;
    margin-bottom: 0.45rem;
}

.kpi-value {
    font-size: clamp(1.55rem, 2.4vw, 2rem);
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #f8fafc;
    line-height: 1.12;
}

.kpi-value-segment {
    font-size: 1.08rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.32;
}

.kpi-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.24rem 0.62rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    width: fit-content;
    margin-top: 0.65rem;
}

.badge-good {
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.36);
    color: #6ee7b7;
}

.badge-warn {
    background: rgba(245, 158, 11, 0.15);
    border: 1px solid rgba(245, 158, 11, 0.38);
    color: #fcd34d;
}

.badge-risk {
    background: rgba(239, 68, 68, 0.15);
    border: 1px solid rgba(239, 68, 68, 0.38);
    color: #fca5a5;
}

.badge-info {
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.36);
    color: #7dd3fc;
}

.kpi-submeta {
    margin-top: 0.55rem;
    font-size: 0.77rem;
    color: #94a3b8;
}

/* Progress Bars */
div[data-testid="stProgress"] > div > div > div {
    background: linear-gradient(90deg, #6366f1, #38bdf8);
    border-radius: 999px;
}

div[data-testid="stProgress"] > div > div {
    background-color: rgba(148, 163, 184, 0.15);
    border-radius: 999px;
}

/* Recommended Business Actions Section */
.action-panel {
    margin-top: 0.85rem;
    padding: 1.25rem 1.4rem;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(17, 24, 39, 0.94) 0%, rgba(15, 23, 42, 0.9) 100%);
    border: 1px solid var(--border-subtle);
    border-left-width: 4px;
    box-shadow: 0 14px 34px -22px rgba(0, 0, 0, 0.85);
}

.action-good { border-left-color: #10b981; }
.action-warn { border-left-color: #f59e0b; }
.action-risk { border-left-color: #ef4444; }

.action-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.55rem;
}

.action-title {
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #cbd5e1;
}

.action-body {
    font-size: 1.02rem;
    font-weight: 600;
    color: #f8fafc;
    line-height: 1.5;
    margin: 0;
}

.action-context {
    margin-top: 0.65rem;
    padding-top: 0.65rem;
    border-top: 1px solid rgba(148, 163, 184, 0.12);
    display: flex;
    flex-wrap: wrap;
    gap: 1.25rem;
    font-size: 0.8rem;
    color: #94a3b8;
}

.disclaimer-box {
    margin-top: 0.95rem;
    padding: 0.7rem 0.95rem;
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.6);
    border: 1px solid rgba(148, 163, 184, 0.12);
    color: #94a3b8;
    font-size: 0.78rem;
    line-height: 1.45;
}

@media (max-width: 768px) {
    .block-container {
        padding-top: 1rem;
        padding-left: 0.9rem;
        padding-right: 0.9rem;
    }
    .hero-shell {
        padding: 1.25rem 1.15rem;
    }
    .kpi-card {
        min-height: auto;
    }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_models"
REQUIRED_FILES = [
    "best_churn_model.joblib",
    "best_return_model.joblib",
    "best_clv_model.joblib",
    "kmeans_segment_model.joblib",
    "segment_scaler.joblib",
    "model_metadata.joblib",
]

missing_files = [name for name in REQUIRED_FILES if not (MODEL_DIR / name).is_file()]
if missing_files:
    st.error("Required trained model files are missing from the saved_models folder.")
    st.code("\n".join(missing_files))
    st.info(
        "Run all cells in Retail_Enhanced_Final.ipynb, download saved_models.zip, "
        "extract it, and upload the extracted saved_models folder to the same "
        "GitHub repository as app.py."
    )
    st.stop()


@st.cache_resource
def load_models(model_dir: str):
    folder = Path(model_dir)
    return {
        "churn": joblib.load(folder / "best_churn_model.joblib"),
        "return": joblib.load(folder / "best_return_model.joblib"),
        "revenue": joblib.load(folder / "best_clv_model.joblib"),
        "kmeans": joblib.load(folder / "kmeans_segment_model.joblib"),
        "segment_scaler": joblib.load(folder / "segment_scaler.joblib"),
        "metadata": joblib.load(folder / "model_metadata.joblib"),
    }


try:
    models = load_models(str(MODEL_DIR))
except Exception as exc:
    st.error(f"Could not load the trained models: {type(exc).__name__}: {exc}")
    st.info(
        "Check that the scikit-learn version in requirements.txt matches the "
        "version used when the models were trained in Colab."
    )
    st.stop()

metadata = models["metadata"]
feature_cols = metadata["feature_cols"]
seg_cols = metadata["seg_cols"]
clip_bounds = metadata.get("feature_clip_bounds", {})
trained_sklearn_version = metadata.get("sklearn_version")
return_threshold = float(metadata.get("return_threshold", 0.5))
return_use_raw_features = bool(metadata.get("return_use_raw_features", False))
clv_target_transform = metadata.get("clv_target_transform", "log1p")
clv_use_raw_features = bool(metadata.get("clv_use_raw_features", False))
segment_names = metadata.get(
    "segment_names",
    {
        0: "High Return-Risk / Inactive Buyers",
        1: "Regular / Moderate Customers",
        2: "VIP High-Value Active Customers",
        3: "Dormant / Churn-Prone Low Spenders",
    },
)
segment_actions = metadata.get(
    "segment_actions",
    {
        0: "Fulfillment & quality action: review product fit, descriptions, product quality and delivery expectations.",
        1: "Growth action: use cross-selling, relevant recommendations and repeat-order reminders.",
        2: "VIP action: provide loyalty rewards, priority support and exclusive offers.",
        3: "Win-back action: offer a relevant promotion and encourage another purchase.",
    },
)

if trained_sklearn_version and trained_sklearn_version != sklearn.__version__:
    st.warning(
        f"Models were trained with scikit-learn {trained_sklearn_version}, "
        f"but this app is using {sklearn.__version__}. Use the exact version "
        "recorded in requirements.txt if model loading or prediction fails."
    )

st.markdown(
    f"""
    <div class="hero-shell">
        <div class="hero-top">
            <span class="brand-pill">
                <span class="brand-dot"></span>
                Retail Intelligence AI
            </span>
            <div class="meta-pills">
                <span class="meta-pill">4 Active ML Modules</span>
                <span class="meta-pill">{len(feature_cols)} Behavioral Features</span>
                <span class="meta-pill">scikit-learn {html.escape(str(sklearn.__version__))}</span>
            </div>
        </div>
        <h1 class="hero-title">E-Commerce Customer Intelligence System</h1>
        <p class="hero-subtitle">
            Real-time predictive analytics for customer churn risk, future order cancellation risk,
            behavioral segmentation, and expected revenue over the next 90 days.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

DEFAULT_INPUTS = {
    "recency": 30,
    "frequency": 5,
    "monetary": 1500.0,
    "total_invoices": 6,
    "cancelled_invoices": 1,
    "cancelled_amount": 50.0,
    "unique_products": 25,
    "tenure_days": 180,
    "items_per_order": 15.0,
}

for input_key, default_val in DEFAULT_INPUTS.items():
    if input_key not in st.session_state:
        st.session_state[input_key] = default_val


def reset_inputs() -> None:
    """Restore all customer input fields to their default baseline values."""
    for input_key, default_val in DEFAULT_INPUTS.items():
        st.session_state[input_key] = default_val


st.markdown(
    """
    <div class="section-bar">
        <p class="section-heading">Customer Purchase Profile</p>
        <span class="currency-note">
            Currency note: amount fields use the original training dataset currency (not converted to BDT).
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.form("customer_prediction_form"):
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-header">
                    <span class="card-step">01</span>
                    <div>
                        <p class="card-title">Purchase Activity</p>
                        <p class="card-desc">Recency, order frequency, and spend volume</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            recency = st.number_input(
                "Days since last purchase",
                min_value=0,
                max_value=5000,
                key="recency",
                help="Number of days since this customer last made a valid purchase.",
            )
            frequency = st.number_input(
                "Successful orders",
                min_value=0,
                max_value=10000,
                key="frequency",
                help="Number of valid purchase invoices, excluding cancelled invoices.",
            )
            monetary = st.number_input(
                "Total amount spent",
                min_value=0.0,
                step=100.0,
                key="monetary",
                help="Total historical purchase amount in the dataset's original currency.",
            )

    with col2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-header">
                    <span class="card-step">02</span>
                    <div>
                        <p class="card-title">Orders & Cancellations</p>
                        <p class="card-desc">Invoice counts and cancellation exposure</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            total_invoices = st.number_input(
                "Total invoices",
                min_value=0,
                max_value=10000,
                key="total_invoices",
                help="Total number of invoices, including cancelled invoices.",
            )
            cancelled_invoices = st.number_input(
                "Cancelled orders",
                min_value=0,
                max_value=10000,
                key="cancelled_invoices",
                help="Number of cancelled or returned invoices in the historical period.",
            )
            cancelled_amount = st.number_input(
                "Total cancelled amount",
                min_value=0.0,
                step=10.0,
                key="cancelled_amount",
                help="Total monetary value associated with cancelled invoices.",
            )

    with col3:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-header">
                    <span class="card-step">03</span>
                    <div>
                        <p class="card-title">Customer History</p>
                        <p class="card-desc">Catalog breadth, tenure, and basket depth</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            unique_products = st.number_input(
                "Different products purchased",
                min_value=0,
                max_value=100000,
                key="unique_products",
                help="Number of distinct products purchased by this customer.",
            )
            tenure_days = st.number_input(
                "Customer history (days)",
                min_value=0,
                max_value=10000,
                key="tenure_days",
                help="Days between the customer's first and last recorded activity.",
            )
            items_per_order = st.number_input(
                "Average items per order",
                min_value=0.0,
                step=1.0,
                key="items_per_order",
                help="Average quantity of items per valid purchase invoice.",
            )

    action_col1, action_col2 = st.columns([3, 1], gap="medium")
    with action_col1:
        submitted = st.form_submit_button(
            "Analyze Customer", type="primary", width="stretch"
        )
    with action_col2:
        reset_clicked = st.form_submit_button(
            "Reset Inputs",
            type="secondary",
            width="stretch",
            on_click=reset_inputs,
            help="Restore all customer profile inputs to their default values.",
        )


def positive_probability(model, input_row: pd.DataFrame) -> float:
    probabilities = model.predict_proba(input_row)[0]
    classes = list(model.classes_)
    return float(probabilities[classes.index(1)]) if 1 in classes else 0.0


if reset_clicked and not submitted:
    st.toast("Inputs reset to default values.")

if submitted:
    if cancelled_invoices > total_invoices:
        st.error("Cancelled orders cannot be greater than total invoices.")
        st.stop()
    if frequency > total_invoices:
        st.error("Successful orders cannot be greater than total invoices.")
        st.stop()

    average_order_value = monetary / frequency if frequency > 0 else 0.0
    cancellation_rate = (
        cancelled_invoices / total_invoices if total_invoices > 0 else 0.0
    )

    customer_features = {
        "Recency": float(recency),
        "Frequency": float(frequency),
        "Monetary": float(monetary),
        "Total_Invoices": float(total_invoices),
        "Cancelled_Invoices": float(cancelled_invoices),
        "Cancelled_Amount": float(cancelled_amount),
        "Unique_Products": float(unique_products),
        "Tenure_Days": float(tenure_days),
        "Avg_Order_Value": float(average_order_value),
        "Return_Rate": float(cancellation_rate),
        "Items_Per_Order": float(items_per_order),
    }

    try:
        raw_row = pd.DataFrame([customer_features]).reindex(columns=feature_cols)
        if raw_row.isna().any().any():
            missing_cols = raw_row.columns[raw_row.isna().any()].tolist()
            raise ValueError(f"Feature mismatch. Missing or unmapped fields: {missing_cols}")

        row = raw_row.copy()
        for col, bounds in clip_bounds.items():
            if col in row.columns:
                row[col] = row[col].clip(
                    lower=float(bounds["lower"]),
                    upper=float(bounds["upper"]),
                )

        return_input = raw_row if return_use_raw_features else row
        churn_probability = positive_probability(models["churn"], row)
        cancellation_probability = positive_probability(models["return"], return_input)
        churn_prediction = int(models["churn"].predict(row)[0])
        cancellation_prediction = int(cancellation_probability >= return_threshold)

        revenue_input = raw_row if clv_use_raw_features else row
        predicted_revenue_raw = float(models["revenue"].predict(revenue_input)[0])
        if clv_target_transform == "direct":
            future_revenue_90d = max(predicted_revenue_raw, 0.0)
        else:
            future_revenue_90d = float(np.expm1(max(predicted_revenue_raw, 0.0)))

        segment_input = row.reindex(columns=seg_cols)
        if segment_input.isna().any().any():
            raise ValueError("Segmentation feature columns do not match model metadata.")
        scaled_segment_input = models["segment_scaler"].transform(segment_input)
        cluster_id = int(models["kmeans"].predict(scaled_segment_input)[0])
        segment_label = segment_names.get(cluster_id, f"Customer Segment {cluster_id}")

    except Exception as exc:
        st.error(f"Prediction could not be completed: {type(exc).__name__}: {exc}")
        st.stop()

    st.markdown(
        """
        <div class="section-bar" style="margin-top: 1.5rem;">
            <p class="section-heading">Intelligence Overview & Model Predictions</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    churn_badge_cls = "badge-risk" if churn_prediction == 1 else "badge-good"
    churn_status_text = "High churn risk" if churn_prediction == 1 else "Likely to remain active"

    return_badge_cls = "badge-warn" if cancellation_prediction == 1 else "badge-good"
    return_status_text = (
        "Cancellation Risk Detected"
        if cancellation_prediction == 1
        else "Risk Not Flagged"
    )

    kpi1, kpi2, kpi3, kpi4 = st.columns(4, gap="medium")

    with kpi1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div>
                    <div class="kpi-label">Churn Probability</div>
                    <div class="kpi-value">{churn_probability:.1%}</div>
                </div>
                <div>
                    <span class="kpi-badge {churn_badge_cls}">{html.escape(churn_status_text)}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(
            float(np.clip(churn_probability, 0.0, 1.0)),
            text=f"Churn risk score: {churn_probability:.1%}",
        )

    with kpi2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div>
                    <div class="kpi-label">Return Risk Probability</div>
                    <div class="kpi-value">{cancellation_probability:.1%}</div>
                </div>
                <div>
                    <span class="kpi-badge {return_badge_cls}">{html.escape(return_status_text)}</span>
                    <div class="kpi-submeta">Model threshold: {return_threshold:.0%}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(
            float(np.clip(cancellation_probability, 0.0, 1.0)),
            text=f"Cancellation probability: {cancellation_probability:.1%}",
        )

    with kpi3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div>
                    <div class="kpi-label">Customer Segment</div>
                    <div class="kpi-value-segment">{html.escape(str(segment_label))}</div>
                </div>
                <div>
                    <span class="kpi-badge badge-info">Cluster {cluster_id}</span>
                    <div class="kpi-submeta">K-Means behavioral cohort</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div>
                    <div class="kpi-label">Expected 90-Day Revenue</div>
                    <div class="kpi-value">{future_revenue_90d:,.2f}</div>
                </div>
                <div>
                    <span class="kpi-badge badge-good">Next 90 Days</span>
                    <div class="kpi-submeta">Avg order value: {average_order_value:,.2f}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if churn_prediction == 1 and cancellation_prediction == 1:
        recommendation = (
            "Retention outreach and order-experience review recommended: address recent "
            "purchase friction and follow up with a targeted retention offer."
        )
        action_cls = "action-risk"
        priority_badge_cls = "badge-risk"
        priority_label = "Retention & Fulfillment Review"
    elif churn_prediction == 1:
        recommendation = (
            "Consider a targeted win-back campaign or relevant product recommendation "
            "to encourage a repeat purchase."
        )
        action_cls = "action-warn"
        priority_badge_cls = "badge-warn"
        priority_label = "Retention Opportunity"
    elif cancellation_prediction == 1:
        recommendation = (
            "Cancellation likelihood exceeds the baseline threshold: consider verifying "
            "order expectations, product specifications, and delivery communication."
        )
        action_cls = "action-warn"
        priority_badge_cls = "badge-warn"
        priority_label = "Order & Fulfillment Review"
    else:
        recommendation = segment_actions.get(
            cluster_id, "Maintain standard customer engagement."
        )
        action_cls = "action-good"
        priority_badge_cls = "badge-good"
        priority_label = "Engagement & Growth"

    st.markdown(
        f"""
        <div class="action-panel {action_cls}">
            <div class="action-top">
                <span class="action-title">Recommended Business Actions</span>
                <span class="kpi-badge {priority_badge_cls}" style="margin-top:0;">{html.escape(priority_label)}</span>
            </div>
            <p class="action-body">{html.escape(recommendation)}</p>
            <div class="action-context">
                <span><strong>Segment:</strong> {html.escape(str(segment_label))} (Cluster {cluster_id})</span>
                <span><strong>Derived Avg Order Value:</strong> {average_order_value:,.2f}</span>
                <span><strong>Derived Cancellation Rate:</strong> {cancellation_rate:.1%}</span>
            </div>
        </div>
        <div class="disclaimer-box">
            These are estimates produced by the trained models from historical data. They are not
            guarantees. The 90-day revenue result is a forecast for the next prediction window,
            not a true lifetime-value estimate.
        </div>
        """,
        unsafe_allow_html=True,
    )
