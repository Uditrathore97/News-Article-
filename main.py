from src.data_preprocessing import preprocess_data
from src.train import train_model
from src.evaluate import evaluate_model

def main():
    preprocess_data()
    train_model()
    accuracy = evaluate_model()
    print(f"\n🎯 Final Model Accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    main()
