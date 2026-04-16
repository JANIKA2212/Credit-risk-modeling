import pandas as pd
from src.utils.data_loader import download_data, load_raw_data
from src.preprocessing.preprocessing import preprocess_data, get_train_test_split
from src.models.model_trainer import train_models
from src.evaluation.evaluator import evaluate_best_model
import os

def run_pipeline():
    print("--- Starting Credit Risk Modeling Pipeline ---")
    
    # 1. Data Loading
    download_data()
    raw_df = load_raw_data()
    print(f"Data Loaded: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns")
    
    # 2. Preprocessing
    print("\nProcessing data...")
    processed_df = preprocess_data(raw_df, is_training=True)
    processed_df.to_csv("data/loan_data_processed.csv", index=False)
    
    X_train, X_test, y_train, y_test = get_train_test_split(processed_df)
    
    # 3. Model Training
    print("\nTraining models...")
    results, best_name = train_models(X_train, y_train, X_test, y_test)
    
    # 4. Evaluation
    print("\nEvaluating best model...")
    evaluate_best_model(X_test, y_test)
    
    print("\n--- Pipeline Completed Successfully ---")
    print(f"Best Model found: {best_name}")
    print("Check 'src/evaluation/results' for metrics and plots.")

if __name__ == "__main__":
    run_pipeline()
