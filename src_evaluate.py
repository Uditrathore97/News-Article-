import pandas as pd
import pickle
from sklearn.metrics import accuracy_score, confusion_matrix
from src.config import DATA_PROCESSED, MODEL_PATH, METRICS_PATH

def evaluate_model():
    df = pd.read_csv(DATA_PROCESSED)

    X = df["text"]
    y = df["category"]

    with open(MODEL_PATH, "rb") as f:
        model, vectorizer = pickle.load(f)

    X_vec = vectorizer.transform(X)
    predictions = model.predict(X_vec)

    accuracy = accuracy_score(y, predictions)
    cm = confusion_matrix(y, predictions)

    with open(METRICS_PATH, "w") as f:
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Confusion Matrix:\n{cm}")

    print(f"✅ Model evaluation completed | Accuracy: {accuracy:.4f}")

    return accuracy

if __name__ == "__main__":
    evaluate_model()
