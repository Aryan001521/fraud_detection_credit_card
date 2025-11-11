import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------
# 🎨 Custom Background & Styling
# --------------------------------------------------------
page_bg = """
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #1f1c2c 0%, #928dab 100%);
    color: #f5f5f5;
}
[data-testid="stSidebar"] {
    background-color: rgba(30, 30, 40, 0.9);
}
h1, h2, h3, h4 {
    color: #ffd700 !important;
}
div.stButton > button:first-child {
    background-color: #ff4b4b;
    color: white;
    border-radius: 10px;
    font-weight: bold;
}
div.stDownloadButton > button {
    background-color: #00cc66;
    color: white;
    border-radius: 10px;
    font-weight: bold;
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

# --------------------------------------------------------
# 🧠 Load Model
# --------------------------------------------------------
st.title("💳 Credit Card Fraud Detection Dashboard")
st.markdown("### Detect fraudulent transactions using an advanced **XGBoost ML model**.")
st.markdown("---")

model_path = os.path.join(os.path.dirname(__file__), "models", "xgboost_fraud_model.pkl")

if not os.path.exists(model_path):
    st.error("⚠️ Model file not found! Please ensure 'xgboost_fraud_model.pkl' is in the 'models' folder.")
    st.stop()

model_data = joblib.load(model_path)
model = model_data["model"]
feature_names = model_data["features"]

# --------------------------------------------------------
# 📂 Upload CSV
# --------------------------------------------------------
uploaded_file = st.file_uploader("📁 Upload a transaction dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.write("### 🔍 Uploaded Data Preview")
    st.dataframe(data.head())

    # --------------------------------------------------------
    # ⚙️ Preprocessing
    # --------------------------------------------------------
    scaler = StandardScaler()

    if "Amount" in data.columns:
        data["scaled_Amount"] = scaler.fit_transform(data[["Amount"]])
        data.drop("Amount", axis=1, inplace=True)
    if "Time" in data.columns:
        data["scaled_Time"] = scaler.fit_transform(data[["Time"]])
        data.drop("Time", axis=1, inplace=True)

    # Align with model features
    missing_cols = [col for col in feature_names if col not in data.columns]
    for col in missing_cols:
        data[col] = 0
    data = data[feature_names]

    # --------------------------------------------------------
    # 🧮 Prediction
    # --------------------------------------------------------
    predictions = model.predict(data)
    data["Fraud Prediction"] = predictions

    fraud_count = int(data["Fraud Prediction"].sum())
    total_count = len(data)
    legit_count = total_count - fraud_count
    fraud_percent = round((fraud_count / total_count) * 100, 2)

    # --------------------------------------------------------
    # 📊 Visualizations
    # --------------------------------------------------------
    st.markdown("---")
    st.header("📈 Prediction Summary")

    col1, col2, col3 = st.columns(3)
    col1.metric("✅ Total Transactions", total_count)
    col2.metric("⚠️ Fraudulent", fraud_count)
    col3.metric("💹 Fraud Percentage", f"{fraud_percent}%")

    # Pie Chart
    fig_pie = px.pie(
        names=["Legit", "Fraudulent"],
        values=[legit_count, fraud_count],
        color=["Legit", "Fraudulent"],
        color_discrete_map={"Legit": "lightgreen", "Fraudulent": "red"},
        title="🧩 Fraud vs Legit Transactions"
    )
    st.plotly_chart(fig_pie, use_container_width=True)

    # Bar Chart
    fig_bar = px.bar(
        x=["Legit", "Fraudulent"],
        y=[legit_count, fraud_count],
        color=["Legit", "Fraudulent"],
        color_discrete_map={"Legit": "lightgreen", "Fraudulent": "red"},
        title="📊 Transaction Count Comparison"
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("🔍 Sample Predictions")
    st.dataframe(data.head(10))

    # Download predictions
    csv = data.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Prediction Results",
        data=csv,
        file_name="fraud_predictions.csv",
        mime="text/csv"
    )

else:
    st.info("👆 Please upload a CSV file to start fraud detection.")

st.markdown("---")
st.caption("Developed by Aryan Sharma 💻 | Powered by XGBoost & Streamlit 💙")
