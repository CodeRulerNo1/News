import pandas as pd
import joblib
import os
import logging
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
import config

logger = logging.getLogger(__name__)

def train_and_save():
    """
    Trains a Multinomial Naive Bayes classifier.
    Includes an internal TF-IDF fitting step to ensure consistency.
    """
    processed_path = config.PATHS["processed_data"]
    
    if not os.path.exists(processed_path):
        logger.error("Processed data missing. Run preprocessing first.")
        return

    df = pd.read_csv(processed_path)
    
    # Split using the configured ratio
    train_text, _, y_train, _ = train_test_split(
        df['clean_text'], 
        df['category'], 
        test_size=config.MODEL_PARAMS["test_size"], 
        random_state=config.MODEL_PARAMS["random_state"]
    )

    logger.info(f"Training on {len(train_text)} samples...")

    # Vectorization
    vectorizer = TfidfVectorizer(
        max_features=config.MODEL_PARAMS["tfidf_max_features"], 
        stop_words='english'
    )
    X_train = vectorizer.fit_transform(train_text)

    # Model Training
    clf = MultinomialNB()
    clf.fit(X_train, y_train)

    # Persistence
    os.makedirs(os.path.dirname(config.PATHS["model"]), exist_ok=True)
    joblib.dump(clf, config.PATHS["model"])
    joblib.dump(vectorizer, config.PATHS["vectorizer"])
    
    logger.info("Model and Vectorizer persisted to 'models/' directory.")

if __name__ == "__main__":
    config.setup_logging()
    train_and_save()