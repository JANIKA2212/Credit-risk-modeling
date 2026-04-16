import pandas as pd
import os

DATA_URL = "https://raw.githubusercontent.com/subashgandyer/datasets/master/loan_train.csv"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data")
RAW_DATA_PATH = os.path.join(DATA_DIR, "loan_data_raw.csv")

def download_data():
    """Download the dataset if it doesn't exist."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    if not os.path.exists(RAW_DATA_PATH):
        print(f"Downloading data from {DATA_URL}...")
        df = pd.read_csv(DATA_URL)
        df.to_csv(RAW_DATA_PATH, index=False)
        print(f"Data saved to {RAW_DATA_PATH}")
    else:
        print("Data already exists locally.")

def load_raw_data():
    """Load the raw dataset into a pandas DataFrame."""
    if not os.path.exists(RAW_DATA_PATH):
        download_data()
    return pd.read_csv(RAW_DATA_PATH)

if __name__ == "__main__":
    download_data()
    df = load_raw_data()
    print(df.head())
    print(df.info())
