import os
import logging

# Project Root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Path Configurations
PATHS = {
    "raw_data": os.path.join(BASE_DIR, "data", "raw", "raw_data.csv"),
    "processed_data": os.path.join(BASE_DIR, "data", "processed", "processed_data.csv"),
    "model": os.path.join(BASE_DIR, "models", "news_classifier.pkl"),
    "vectorizer": os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl"),
    "metrics": os.path.join(BASE_DIR, "results", "metrics.txt")
}

# Model Hyperparameters
MODEL_PARAMS = {
    "test_size": 0.2,
    "random_state": 42,
    "tfidf_max_features": 5000
}

def setup_logging():
    """Sets up a clean logging format for the terminal."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S"
    )