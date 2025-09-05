import streamlit as st
import numpy as np
import joblib

# -----------------------
# Load trained model & scaler
# -----------------------
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

# -----------------------
# Streamlit UI
# -----------------------
st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳")
st.title("💳 Credit Card Fraud Detection Demo")
st.write("Enter transaction details below to predict whether it's **Fraudulent or Safe**.")

# User inputs
amount = st.number_input("💰 Transaction Amount (₹)", min_value=1.0, value=1000.0)
hour = st.slider("🕒 Transaction Time (Hour of Day)", 0, 23, 12)
frequency = st.number_input("🔄 Transactions Made Today", min_value=1, value=1)

# Prediction
if st.button("🔍 Predict Fraud"):
    features = np.array([[amount, hour, frequency]])
    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)[0]
    prob = model.predict_proba(features_scaled)[0][1]  # fraud probability

    if prediction == 1:
        st.error(f"⚠️ Fraud Detected! (Fraud Probability: {prob:.2%})")
    else:
        st.success(f"✅ Transaction is Safe (Fraud Probability: {prob:.2%})")
