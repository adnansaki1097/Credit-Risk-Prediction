import streamlit as st
import pandas as pd
import joblib

# Page config
st.set_page_config(page_title="Loan Approval Prediction", layout="centered")

# Load model & preprocessor
@st.cache_resource
def load_artifacts():
    model = joblib.load("model/credit_model.pkl")
    preprocessor = joblib.load("model/preprocessor.pkl")
    return model, preprocessor

model, preprocessor = load_artifacts()

# Get feature names from preprocessor
num_features = preprocessor.transformers_[0][2]
cat_features = preprocessor.transformers_[1][2]

# ---- UI ----
st.title("🏦 Loan Approval Checker")
st.write("Fill in a few details to check loan approval probability.")

st.divider()

# ---- USER INPUT (ONLY FEW FIELDS) ----
age = st.number_input("Age", min_value=18, max_value=70, value=30)
annual_income = st.number_input("Annual Income", min_value=0.0, value=500000.0)
loan_amount = st.number_input("Loan Amount", min_value=0.0, value=200000.0)
loan_duration = st.number_input("Loan Duration (months)", min_value=1, value=24)

employment_status = st.selectbox(
    "Employment Status",
    ["employed", "self-employed", "unemployed", "unknown"]
)

credit_score = st.slider("Credit Score", 300, 850, 650)

st.divider()

# ---- BUILD FULL INPUT DATA (IMPORTANT PART) ----
def build_full_input():
    data = {}

    # Numeric defaults
    for col in num_features:
        data[col] = 0.0

    # Categorical defaults
    for col in cat_features:
        data[col] = "unknown"

    # Override with user inputs (map to real column names if present)
    if "Age" in data:
        data["Age"] = age
    if "AnnualIncome" in data:
        data["AnnualIncome"] = annual_income
    if "LoanAmount" in data:
        data["LoanAmount"] = loan_amount
    if "LoanDuration" in data:
        data["LoanDuration"] = loan_duration
    if "EmploymentStatus" in data:
        data["EmploymentStatus"] = employment_status
    if "CreditScore" in data:
        data["CreditScore"] = credit_score

    return pd.DataFrame([data])


# ---- PREDICTION ----
if st.button("Predict Loan Approval"):
    try:
        input_df = build_full_input()
        X_processed = preprocessor.transform(input_df)

        prediction = model.predict(X_processed)[0]
        probability = model.predict_proba(X_processed)[0][1]

        if prediction == 1:
            st.success(f"✅ Loan Approved\n\nConfidence: {probability*100:.1f}%")
        else:
            st.error(f"❌ Loan Rejected\n\nRisk Score: {probability*100:.1f}%")

    except Exception as e:
        st.error("Prediction failed.")
        st.code(str(e))
