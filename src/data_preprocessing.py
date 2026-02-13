import pandas as pd
import re
import os
import logging
from sklearn.datasets import fetch_20newsgroups
from typing import Optional
import config

logger = logging.getLogger(__name__)

def load_raw_dataset() -> pd.DataFrame:
    """
    Fetches the 20newsgroups dataset. If local copy exists, loads it; 
    otherwise downloads and caches it.
    """
    raw_path = config.PATHS["raw_data"]
    
    if os.path.exists(raw_path):
        logger.info(f"Loading existing raw data from {raw_path}")
        return pd.read_csv(raw_path)

    logger.info("Dataset not found locally. Fetching from sklearn...")
    try:
        # We remove headers, footers, and quotes to make the task harder and more realistic
        newsgroups = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'))
        df = pd.DataFrame({'text': newsgroups.data, 'target': newsgroups.target})
        
        # Map IDs to human-readable labels
        target_names = newsgroups.target_names
        df['category'] = df['target'].apply(lambda x: target_names[x])
        
        os.makedirs(os.path.dirname(raw_path), exist_ok=True)
        df.to_csv(raw_path, index=False)
        return df
    except Exception as e:
        logger.error(f"Failed to fetch dataset: {e}")
        raise

def clean_text(text: any) -> str:
    """
    Sanitizes input text by removing non-alphabetic characters and 
    normalizing whitespace.
    """
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    # Remove everything except letters and spaces
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Collapse multiple spaces into one
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def run_preprocessing_pipeline():
    """Executes the full cleaning workflow."""
    df = load_raw_dataset()
    
    logger.info("Cleaning text data and handling missing values...")
    df = df.dropna(subset=['text', 'category'])
    df['clean_text'] = df['text'].apply(clean_text)
    
    # Drop rows that became empty after cleaning
    df = df[df['clean_text'] != ""]
    
    processed_path = config.PATHS["processed_data"]
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_csv(processed_path, index=False)
    logger.info(f"Processed data cached at {processed_path}")

if __name__ == "__main__":
    config.setup_logging()
    run_preprocessing_pipeline()