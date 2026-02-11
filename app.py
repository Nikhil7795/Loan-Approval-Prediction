import streamlit as st
import pandas as pd
import joblib
#streamlit run app.py
pipeline = joblib.load("Notebook\loan_pipeline.pkl")

st.title("Loan Approval Prediction System")

age = st.slider("Person Age", 18, 100, 25)
income = st.slider("Income Per Anumn", 10000, 3000000, 50000)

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

    prob_default = pipeline.predict_proba(input_data)[0][1]#we get 2 prob one for repay and other for deafult

    st.subheader("Risk Analysis")

    st.write(f"Probability of Default: {prob_default:.2f}")

    if prob_default < 0.35:
        st.success("✅ Loan Approved (Low Risk)")
    elif prob_default < 0.60:
        st.warning("⚠️ Manual Review Required (Medium Risk)")
    else:
        st.error("❌ Loan Rejected (High Risk)")







