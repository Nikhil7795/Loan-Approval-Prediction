import streamlit as st
import pandas as pd
import joblib

pipeline = joblib.load(r"artifacts\loan_pipeline.pkl")

st.title("Loan Approval Prediction System")

age = st.slider("Person Age", 18, 100, 25)
income = st.slider("Income", 10000, 300000, 50000)

gender = st.selectbox("Gender", ["female", "male"])

education = st.selectbox(
    "Education",
    ["Associate", "Bachelor", "Doctorate", "High School", "Master"]
)

home_ownership = st.selectbox(
    "Home Ownership",
    ["MORTGAGE", "OTHER", "OWN", "RENT"]
)

loan_intent = st.selectbox(
    "Loan Intent",
    ["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"]
)

previous_default = st.selectbox("Previous Loan Default", ["No", "Yes"])

loan_amnt = st.slider("Loan Amount", 5000, 500000, 100000)
loan_int_rate = st.slider("Loan Interest Rate (%)", 1.0, 30.0, 10.0)
emp_exp = st.slider("Employment Experience (years)", 0, 40, 5)
cred_hist = st.slider("Credit History Length (years)", 0, 30, 5)
credit_score = st.slider("Credit Score", 300, 850, 650)


# -------------------------
# PREDICTION
# -------------------------
if st.button("Check Loan Approval"):

    loan_percent_income = loan_amnt / income

    input_data = pd.DataFrame([{
        "person_age": age,
        "person_gender": gender,
        "person_education": education,
        "person_income": income,
        "person_emp_exp": emp_exp,
        "person_home_ownership": home_ownership,
        "loan_amnt": loan_amnt,
        "loan_intent": loan_intent,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_cred_hist_length": cred_hist,
        "credit_score": credit_score,
        "previous_loan_defaults_on_file": previous_default
    }])

    # match training column order
    input_data = input_data[pipeline.feature_names_in_]

    # 🔍 DEBUG PRINTS
    print("\n===== STREAMLIT INPUT DATA =====")
    print(input_data)
    print("\n===== DTYPES =====")
    print(input_data.dtypes)
    print("\n===== VALUES LIST =====")
    print(input_data.values)
    print("===============================\n")

    prediction = pipeline.predict(input_data)[0]

    if prediction == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")
