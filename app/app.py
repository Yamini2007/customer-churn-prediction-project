"""
Customer Churn Prediction App
A Streamlit web app that predicts whether a customer is likely to churn,
using a trained Logistic Regression model.

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import joblib
import os

# ── PAGE CONFIG ───────────────────────────────────────────────────────────
st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="centered")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

# ── LOAD ARTIFACTS ────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "logistic_regression.pkl"))
    # Logistic Regression was trained on scaled data, so the app must scale too
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
    feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
    return model, scaler, encoders, feature_names

model, scaler, encoders, feature_names = load_artifacts()

# ── UI ────────────────────────────────────────────────────────────────────
st.title("📊 Customer Churn Prediction")
st.markdown(
    "Predict whether a telecom customer is likely to **churn** (leave the service) "
    "based on their account details. Powered by a **Logistic Regression** classifier."
)

st.divider()
st.subheader("Customer Details")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Has Partner", ["No", "Yes"])
    dependents = st.selectbox("Has Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone_service = st.selectbox("Phone Service", ["No", "Yes"])
    multiple_lines = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])

with col2:
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
    payment_method = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0)
    total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 1000.0)

# ── PREDICTION ────────────────────────────────────────────────────────────
if st.button("🔍 Predict Churn", type="primary", use_container_width=True):

    raw_input = {
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    # Build dataframe in correct feature order
    input_df = pd.DataFrame([raw_input])

    # Apply label encoders to categorical columns
    for col, le in encoders.items():
        if col == "Churn":
            continue
        if col in input_df.columns:
            try:
                input_df[col] = le.transform(input_df[col])
            except ValueError:
                # Unseen category fallback -> use most frequent class (0)
                input_df[col] = 0

    # Reorder columns to match training feature order
    input_df = input_df[feature_names]

    # Scale the input the same way as the training data
    input_scaled = scaler.transform(input_df)

    proba = model.predict_proba(input_scaled)[0][1]
    prediction = model.predict(input_scaled)[0]

    st.divider()
    if prediction == 1:
        st.error(f"⚠️ **High risk of churn** — Probability: {proba*100:.1f}%")
        st.markdown(
            "**Suggested retention actions:** offer a longer-term contract discount, "
            "bundle tech support / online security, or provide a loyalty discount."
        )
    else:
        st.success(f"✅ **Low risk of churn** — Probability: {proba*100:.1f}%")

    st.progress(min(float(proba), 1.0))

st.divider()
st.caption(
    "Model: Logistic Regression | Trained on IBM Telco Customer Churn dataset"
)
