import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Set page configuration
st.set_page_config(page_title="Loan Approval Predictor", layout="centered")

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

# Function to load the model safely
@st.cache_resource
def load_loan_model():
    # Adjusted path to look for the model file
    model_path = '../model/loan_model.pkl'
    if os.path.exists(model_path):
        return joblib.load(model_path)
    else:
        # Fallback for different directory structures
        return joblib.load('loan_model.pkl')

try:
    model = load_loan_model()
except Exception as e:
    st.error(f"Could not load the model. Ensure 'loan_model.pkl' exists in the 'model/' folder.")
    st.stop()

# Header Section
st.title("🏦 Loan Approval Prediction System")
st.write("Enter the applicant details below to check the likelihood of loan approval.")

# Form for user input
with st.form("loan_form"):
    st.subheader("Applicant Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        no_of_dependents = st.number_input("Number of Dependents", min_value=0, max_value=20, value=0)
        education = st.selectbox("Education Level", options=["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed?", options=["Yes", "No"])
        income_annum = st.number_input("Annual Income (₹)", min_value=0, step=10000, value=500000)
        loan_amount = st.number_input("Loan Amount Requested (₹)", min_value=0, step=10000, value=1000000)
        loan_term = st.number_input("Loan Term (Months)", min_value=1, max_value=360, value=12)

    with col2:
        cibil_score = st.slider("CIBIL Score", min_value=300, max_value=900, value=600)
        residential_assets = st.number_input("Residential Assets Value (₹)", min_value=0, step=10000, value=0)
        commercial_assets = st.number_input("Commercial Assets Value (₹)", min_value=0, step=10000, value=0)
        luxury_assets = st.number_input("Luxury Assets Value (₹)", min_value=0, step=10000, value=0)
        bank_assets = st.number_input("Bank Asset Value (₹)", min_value=0, step=10000, value=0)

    # Submit Button
    submit_button = st.form_submit_button(label="Predict Loan Status")

if submit_button:
    # Preprocessing inputs to match model training
    # Map categorical values to numerical
    edu_val = 1 if education == "Graduate" else 0
    emp_val = 1 if self_employed == "Yes" else 0
    
    # Create input array (order must match the training features)
    features = np.array([[
        no_of_dependents, edu_val, emp_val, income_annum, 
        loan_amount, loan_term, cibil_score, residential_assets, 
        commercial_assets, luxury_assets, bank_assets
    ]])
    
    # Make Prediction
    prediction = model.predict(features)
    probability = model.predict_proba(features)[0][1] # Probability of Approval

    st.divider()
    
    # Display Results
    if prediction[0] == 1:
        st.success(f"### 🎉 Result: Loan Approved!")
        st.write(f"Confidence Score: **{probability * 100:.2f}%**")
        st.info("The applicant meets the primary criteria for loan disbursement.")
    else:
        st.error(f"### ❌ Result: Loan Rejected")
        st.write(f"Approval Probability: **{probability * 100:.2f}%**")
        st.warning("The applicant does not meet the minimum requirements at this time, primarily due to credit risk or asset valuation.")

# Sidebar Information
st.sidebar.header("About the Project")
st.sidebar.info("""
This application uses a Random Forest Machine Learning model to predict loan eligibility. 
The system analyzes key factors like CIBIL scores and asset values to ensure efficient processing.
""")