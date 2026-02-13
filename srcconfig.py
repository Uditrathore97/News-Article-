import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_RAW = os.path.join(BASE_DIR, "data/raw/bbc_news.csv")
DATA_PROCESSED = os.path.join(BASE_DIR, "data/processed/data.csv")

MODEL_PATH = os.path.join(BASE_DIR, "models/news_classifier.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "results/metrics.txt")
