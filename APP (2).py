import streamlit as st
import pickle
import pandas as pd

st.title("Customer Churn Prediction")
st.write("Customer company chhodega ya nahi, ye predict karo")

model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
columns = pickle.load(open('columns.pkl', 'rb'))

# ---------- Part 1: User Inputs ----------

gender = st.selectbox("Gender", ["Female", "Male"])
senior = st.selectbox("Senior Citizen?", ["No", "Yes"])
partner = st.selectbox("Partner hai?", ["No", "Yes"])
dependents = st.selectbox("Dependents hai?", ["No", "Yes"])
tenure = st.slider("Tenure (months)", 0, 72, 12)
phone = st.selectbox("Phone Service?", ["No", "Yes"])
multiple_lines = st.selectbox("Multiple Lines?", ["No", "Yes", "No phone service"])
internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
online_security = st.selectbox("Online Security?", ["No", "Yes", "No internet service"])
online_backup = st.selectbox("Online Backup?", ["No", "Yes", "No internet service"])
device_protection = st.selectbox("Device Protection?", ["No", "Yes", "No internet service"])
tech_support = st.selectbox("Tech Support?", ["No", "Yes", "No internet service"])
streaming_tv = st.selectbox("Streaming TV?", ["No", "Yes", "No internet service"])
streaming_movies = st.selectbox("Streaming Movies?", ["No", "Yes", "No internet service"])
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = st.selectbox("Paperless Billing?", ["No", "Yes"])
payment = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
)
monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
total = st.number_input("Total Charges", 0.0, 10000.0, 1000.0)

# ---------- Part 2: Prediction ----------

if st.button("Predict"):

    # 1. Inputs ko ek DataFrame me badlo (original Telco column names)
    input_df = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [1 if senior == "Yes" else 0],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
        "PhoneService": [phone],
        "MultipleLines": [multiple_lines],
        "InternetService": [internet],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection],
        "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless],
        "PaymentMethod": [payment],
        "MonthlyCharges": [monthly],
        "TotalCharges": [total],
    })

    # 2. Text columns ko 0/1 columns me badlo, phir 30 columns se align karo
    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=columns, fill_value=0)

    # 3. Scale karo aur probability nikalo
    input_scaled = scaler.transform(input_df)
    prob = model.predict_proba(input_scaled)[0][1]

    # 4. Threshold 0.35 ke hisaab se result dikhao
    if prob >= 0.35:
        st.error("Customer churn karega (risk hai)")
    else:
        st.success("Customer nahi jayega")

    st.write(f"Churn probability: {prob * 100:.2f}%")
