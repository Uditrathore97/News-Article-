import pandas as pd
import re
from sklearn.model_selection import train_test_split
from src.config import DATA_RAW, DATA_PROCESSED

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text

def preprocess_data():
    df = pd.read_csv(DATA_RAW)
    df.dropna(inplace=True)

    df["text"] = df["text"].apply(clean_text)

    df.to_csv(DATA_PROCESSED, index=False)
    print("✅ Data preprocessing completed")

    return df

if __name__ == "__main__":
    preprocess_data()
