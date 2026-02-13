import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os
import sys

# Add src to path to import config
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config

def get_tfidf_vectorizer(max_features=5000):
    """
    Returns an initialized TF-IDF vectorizer.
    """
    return TfidfVectorizer(max_features=max_features, stop_words='english')

def perform_feature_engineering():
    """
    Standalone execution to demonstrate feature engineering.
    """
    print("Performing feature engineering demo...")
    if not os.path.exists(config.PATHS["processed_data"]):
        print("Processed data not found. Please run data_preprocessing.py first.")
        return

    df = pd.read_csv(config.PATHS["processed_data"])
    tfidf = get_tfidf_vectorizer()
    X = tfidf.fit_transform(df['clean_text'])
    
    # Save for demo purposes
    os.makedirs(os.path.dirname(config.PATHS["vectorizer"]), exist_ok=True)
    joblib.dump(tfidf, config.PATHS["vectorizer"])
    print(f"TF-IDF Vectorizer saved to {config.PATHS['vectorizer']}")
    return X, df['category']

if __name__ == "__main__":
    perform_feature_engineering()
