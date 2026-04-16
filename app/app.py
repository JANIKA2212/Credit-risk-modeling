import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from src.preprocessing.preprocessing import preprocess_data

# Set page config
st.set_page_config(page_title="Credit Risk Assessment", layout="wide")

# Load models and artifacts
@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load("src/models/saved/best_model.joblib")
        scaler = joblib.load("data/scaler.joblib")
        label_encoders = joblib.load("data/label_encoders.joblib")
        return model, scaler, label_encoders
    except Exception as e:
        st.error(f"Error loading models. Please run 'python main.py' first. Details: {e}")
        return None, None, None

model, scaler, label_encoders = load_artifacts()

def main():
    st.title("🏦 Credit Risk Prediction System")
    st.markdown("""
    This application predicts whether a loan applicant is likely to default or not.
    Please enter the applicant details below to assess the credit risk.
    """)

    if model is None:
        st.warning("Prediction system is offline. Models not found.")
        return

    # Sidebar for inputs
    st.sidebar.header("Applicant Information")
    
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    married = st.sidebar.selectbox("Married", ["Yes", "No"])
    dependents = st.sidebar.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.sidebar.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.sidebar.selectbox("Self Employed", ["Yes", "No"])
    
    income = st.sidebar.number_input("Applicant Income ($)", min_value=0, value=5000)
    co_income = st.sidebar.number_input("Coapplicant Income ($)", min_value=0, value=0)
    loan_amount = st.sidebar.number_input("Loan Amount (Thousands $)", min_value=0, value=150)
    loan_term = st.sidebar.number_input("Loan Term (Days)", min_value=0, value=360)
    
    credit_history = st.sidebar.selectbox("Credit History", ["Clear (1.0)", "Not Clear (0.0)"])
    property_area = st.sidebar.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    # Map inputs to match dataset format
    input_data = {
        'Gender': gender,
        'Married': married,
        'Dependents': dependents,
        'Education': education,
        'Self_Employed': self_employed,
        'ApplicantIncome': income,
        'CoapplicantIncome': co_income,
        'LoanAmount': loan_amount,
        'Loan_Amount_Term': loan_term,
        'Credit_History': 1.0 if "Clear" in credit_history else 0.0,
        'Property_Area': property_area
    }

    df_input = pd.DataFrame([input_data])

    if st.button("Assess Risk"):
        with st.spinner("Analyzing credit profile..."):
            # Preprocess the input
            # We need to apply the same encoding and scaling
            # The preprocess_data function handles this
            processed_input = df_input.copy()
            
            # Map categories based on training labels
            for col, le in label_encoders.items():
                if col in processed_input.columns:
                    # Handle unseen labels or mismatch
                    val = str(processed_input[col][0])
                    if val not in le.classes_:
                        processed_input[col] = le.classes_[0]
                    else:
                        processed_input[col] = le.transform([val])[0]

            # Scaling
            feature_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 
                           'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 
                           'Credit_History', 'Property_Area']
            
            # Ensure order matches training
            # Note: Credit_History wasn't in label_encoders list in preprocessing.py but it is categorical.
            # In preprocessing.py, it was filled with mode.
            
            # Reorder columns to match the model expectation
            # Let's get the features from the model if possible or use a hardcoded list
            # The model was trained on processed_df.drop('Loan_Status', axis=1)
            # In preprocessing.py, Loan_ID was dropped.
            
            X_input = processed_input[feature_cols] # simplified for now
            X_scaled = scaler.transform(X_input)
            
            # Prediction
            prediction = model.predict(X_scaled)[0]
            probability = model.predict_proba(X_scaled)[0][1]

            # Display Results
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Prediction")
                if prediction == 1:
                    st.success("✅ LOW RISK (Loan Likely Approved)")
                else:
                    st.error("❌ HIGH RISK (Potential Default)")
            
            with col2:
                st.subheader("Risk Score")
                risk_score = (1 - probability) * 100 if prediction == 1 else probability * 100
                st.metric("Probability of Risk", f"{probability*100:.1f}%")
                st.progress(probability)

            st.write("---")
            st.subheader("Key Factors")
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                feat_imp = pd.Series(importances, index=feature_cols).sort_values(ascending=False)
                st.bar_chart(feat_imp)

if __name__ == "__main__":
    main()
