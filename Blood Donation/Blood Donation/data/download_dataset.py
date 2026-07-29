import os
import urllib.request
import pandas as pd

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_PATH = os.path.join(DATA_DIR, "transfusion.data")
CSV_PATH = os.path.join(DATA_DIR, "transfusion.csv")

UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/blood-transfusion/transfusion.data"

def download_dataset():
    os.makedirs(DATA_DIR, exist_ok=True)
    
    if os.path.exists(FILE_PATH):
        print(f"Dataset already exists at: {FILE_PATH}")
    else:
        print(f"Downloading Blood Transfusion dataset from {UCI_URL}...")
        try:
            req = urllib.request.Request(UCI_URL, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as response, open(FILE_PATH, 'wb') as out_file:
                out_file.write(response.read())
            print("Download successful!")
        except Exception as e:
            print(f"Failed to download dataset programmatically: {e}")
            print("Please ensure internet connection or place transfusion.data manually in the data/ folder.")
            return None

    # Standardize column names and save clean CSV
    try:
        df = pd.read_csv(FILE_PATH)
        column_mapping = {
            'Recency (months)': 'Recency',
            'Frequency (times)': 'Frequency',
            'Monetary (c.c. blood)': 'Monetary',
            'Time (months)': 'Time',
            'whether he/she donated blood in March 2007': 'Target'
        }
        df.rename(columns=column_mapping, inplace=True)
        df.to_csv(CSV_PATH, index=False)
        print(f"Cleaned dataset saved to {CSV_PATH}")
        print("Dataset Shape:", df.shape)
        print("Dataset Head:\n", df.head())
        return df
    except Exception as e:
        print(f"Error processing dataset: {e}")
        return None

if __name__ == "__main__":
    download_dataset()
