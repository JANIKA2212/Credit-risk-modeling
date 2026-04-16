import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

def preprocess_data(df, is_training=True, output_dir="data"):
    """
    Preprocess the data. If training, fit and save encoders/scalers.
    If not training, load and use them.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    df = df.copy()
    
    # 1. Drop Loan_ID
    if 'Loan_ID' in df.columns:
        df = df.drop('Loan_ID', axis=1)

    # 2. Handle missing values
    # Categorical columns
    cat_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status', 'Credit_History']
    # Filter columns that exist in df
    cat_cols = [col for col in cat_cols if col in df.columns]
    
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Numerical columns
    num_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term']
    num_cols = [col for col in num_cols if col in df.columns]

    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # 3. Encoding
    # Map Loan_Status to 0 and 1
    if 'Loan_Status' in df.columns:
        df['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0})

    # Encode other categorical columns
    # We'll use Label Encoding for simplicity in this version
    label_encoders = {}
    encode_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area', 'Dependents']
    encode_cols = [col for col in encode_cols if col in df.columns]

    if is_training:
        for col in encode_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
        # Save encoders
        joblib.dump(label_encoders, os.path.join(output_dir, 'label_encoders.joblib'))
    else:
        label_encoders = joblib.load(os.path.join(output_dir, 'label_encoders.joblib'))
        for col in encode_cols:
            le = label_encoders[col]
            # Handle unseen labels by mapping them to the most frequent one or similar (simplified for this task)
            df[col] = df[col].astype(str).apply(lambda x: x if x in le.classes_ else le.classes_[0])
            df[col] = le.transform(df[col])

    # 4. Scaling
    scaler = None
    if is_training:
        scaler = StandardScaler()
        # Scale numerical columns except target
        feature_cols = [col for col in df.columns if col != 'Loan_Status']
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
        # Save scaler
        joblib.dump(scaler, os.path.join(output_dir, 'scaler.joblib'))
    else:
        scaler = joblib.load(os.path.join(output_dir, 'scaler.joblib'))
        feature_cols = [col for col in df.columns if col != 'Loan_Status']
        df[feature_cols] = scaler.transform(df[feature_cols])

    return df

def get_train_test_split(df, test_size=0.2, random_state=42):
    X = df.drop('Loan_Status', axis=1)
    y = df['Loan_Status']
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

if __name__ == "__main__":
    from src.utils.data_loader import load_raw_data
    raw_df = load_raw_data()
    processed_df = preprocess_data(raw_df)
    X_train, X_test, y_train, y_test = get_train_test_split(processed_df)
    print(f"Train set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    processed_df.to_csv("data/loan_data_processed.csv", index=False)
