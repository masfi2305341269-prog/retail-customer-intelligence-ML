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
)

st.title("E-Commerce Customer Intelligence System")
st.caption(
    "Predict customer churn, future cancellation risk, customer segments, "
    "and expected revenue for the next 90 days."
)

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
segment_names = metadata.get(
    "segment_names",
    {
        0: "Dormant / Churn-Prone Customers",
        1: "High Return-Risk Customers",
        2: "VIP / High-Value Customers",
        3: "Regular Customers",
    },
)

if trained_sklearn_version and trained_sklearn_version != sklearn.__version__:
    st.warning(
        f"Models were trained with scikit-learn {trained_sklearn_version}, "
        f"but this app is using {sklearn.__version__}. Use the exact version "
        "recorded in requirements.txt if model loading or prediction fails."
    )

st.divider()
st.subheader("Customer purchase information")
st.write(
    "Enter the customer's historical purchase information. "
    "The model will estimate churn risk, cancellation risk, customer segment, "
    "and revenue over the next 90 days."
)
st.caption(
    "Amount values use the original currency unit of the training dataset; "
    "they have not been converted to Bangladeshi Taka."
)

with st.form("customer_prediction_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        recency = st.number_input(
            "Days since last purchase", min_value=0, max_value=5000, value=30,
            help="Number of days since this customer last made a valid purchase.",
        )
        frequency = st.number_input(
            "Successful orders", min_value=0, max_value=10000, value=5,
            help="Number of valid purchase invoices, excluding cancelled invoices.",
        )
        monetary = st.number_input(
            "Total amount spent", min_value=0.0, value=1500.0, step=100.0,
            help="Total historical purchase amount in the dataset's original currency.",
        )

    with col2:
        total_invoices = st.number_input(
            "Total invoices", min_value=0, max_value=10000, value=6,
            help="Total number of invoices, including cancelled invoices.",
        )
        cancelled_invoices = st.number_input(
            "Cancelled orders", min_value=0, max_value=10000, value=1,
            help="Number of cancelled or returned invoices in the historical period.",
        )
        cancelled_amount = st.number_input(
            "Total cancelled amount", min_value=0.0, value=50.0, step=10.0,
            help="Total value associated with cancelled invoices.",
        )

    with col3:
        unique_products = st.number_input(
            "Different products purchased", min_value=0, max_value=100000, value=25,
            help="Number of distinct products purchased by this customer.",
        )
        tenure_days = st.number_input(
            "Customer history (days)", min_value=0, max_value=10000, value=180,
            help="Days between the customer's first and last recorded activity.",
        )
        items_per_order = st.number_input(
            "Average items per order", min_value=0.0, value=15.0, step=1.0,
            help="Average quantity of items per valid purchase invoice.",
        )

    submitted = st.form_submit_button(
        "Analyze Customer", type="primary", width="stretch"
    )


def positive_probability(model, input_row: pd.DataFrame) -> float:
    probabilities = model.predict_proba(input_row)[0]
    classes = list(model.classes_)
    return float(probabilities[classes.index(1)]) if 1 in classes else 0.0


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
        row = pd.DataFrame([customer_features]).reindex(columns=feature_cols)
        if row.isna().any().any():
            missing_cols = row.columns[row.isna().any()].tolist()
            raise ValueError(f"Feature mismatch. Missing or unmapped fields: {missing_cols}")

        for col, bounds in clip_bounds.items():
            if col in row.columns:
                row[col] = row[col].clip(
                    lower=float(bounds["lower"]),
                    upper=float(bounds["upper"]),
                )

        churn_probability = positive_probability(models["churn"], row)
        cancellation_probability = positive_probability(models["return"], row)
        churn_prediction = int(models["churn"].predict(row)[0])
        cancellation_prediction = int(models["return"].predict(row)[0])

        predicted_log_revenue = float(models["revenue"].predict(row)[0])
        future_revenue_90d = float(np.expm1(max(predicted_log_revenue, 0.0)))

        segment_input = row.reindex(columns=seg_cols)
        if segment_input.isna().any().any():
            raise ValueError("Segmentation feature columns do not match model metadata.")
        scaled_segment_input = models["segment_scaler"].transform(segment_input)
        cluster_id = int(models["kmeans"].predict(scaled_segment_input)[0])
        segment_label = segment_names.get(cluster_id, f"Customer Segment {cluster_id}")

    except Exception as exc:
        st.error(f"Prediction could not be completed: {type(exc).__name__}: {exc}")
        st.stop()

    st.divider()
    st.subheader("Customer analysis results")

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Churn probability", f"{churn_probability:.1%}")
    metric2.metric("Cancellation risk probability", f"{cancellation_probability:.1%}")
    metric3.metric("Estimated next-90-day revenue", f"{future_revenue_90d:,.2f}")

    result1, result2 = st.columns(2)
    with result1:
        st.markdown("**Customer status**")
        if churn_prediction == 1:
            st.error("High churn risk")
        else:
            st.success("Likely to remain active")
        st.progress(float(np.clip(churn_probability, 0.0, 1.0)))

    with result2:
        st.markdown("**Order cancellation status**")
        if cancellation_prediction == 1:
            st.warning("High future cancellation risk")
        else:
            st.success("Low future cancellation risk")
        st.progress(float(np.clip(cancellation_probability, 0.0, 1.0)))

    st.markdown(f"**Customer group:** {segment_label} (Cluster {cluster_id})")

    if churn_prediction == 1 and cancellation_prediction == 1:
        recommendation = (
            "High priority: review the customer's recent experience and plan a "
            "personalized retention action."
        )
        st.warning(recommendation)
    elif churn_prediction == 1:
        recommendation = (
            "Win-back action: offer a relevant promotion and encourage another purchase."
        )
        st.warning(recommendation)
    elif cancellation_prediction == 1:
        recommendation = (
            "Cancellation prevention: review product descriptions, product quality, "
            "and delivery expectations."
        )
        st.warning(recommendation)
    else:
        recommendation = {
            0: "Try a win-back offer or a relevant product bundle.",
            1: "Review product fit, descriptions, quality, and delivery experience.",
            2: "Offer loyalty rewards, priority support, and exclusive access.",
            3: "Use cross-selling and repeat-purchase reminders.",
        }.get(cluster_id, "Maintain engagement with relevant offers.")
        st.success(recommendation)

    st.caption(
        "These are estimates produced by the trained models from historical data. "
        "They are not guarantees. The 90-day revenue result is a forecast for the "
        "next prediction window, not a true lifetime-value estimate."
    )
