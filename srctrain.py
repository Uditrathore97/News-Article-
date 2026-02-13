import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from src.feature_engineering import get_vectorizer
from src.config import DATA_PROCESSED, MODEL_PATH

def train_model():
    df = pd.read_csv(DATA_PROCESSED)

    X = df["text"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    vectorizer = get_vectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump((model, vectorizer), f)

    print("✅ Model training completed")

if __name__ == "__main__":
    train_model()
