import pandas as pd
import joblib
import os
import logging
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import config

logger = logging.getLogger(__name__)

def evaluate_model() -> float:
    """
    Loads the trained artifacts, evaluates on the test set,
    and logs the metrics to a text file.
    """
    processed_path = config.PATHS["processed_data"]
    
    # Load and re-split data to get the exact test set
    df = pd.read_csv(processed_path)
    _, test_text, _, y_test = train_test_split(
        df['clean_text'], 
        df['category'], 
        test_size=config.MODEL_PARAMS["test_size"], 
        random_state=config.MODEL_PARAMS["random_state"]
    )

    # Load artifacts
    try:
        clf = joblib.load(config.PATHS["model"])
        vectorizer = joblib.load(config.PATHS["vectorizer"])
    except FileNotFoundError:
        logger.error("Artifacts missing. Please train the model first.")
        raise

    # Inference
    X_test = vectorizer.transform(test_text)
    y_pred = clf.predict(X_test)

    # Metrics calculation
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    
    # Save to file
    os.makedirs(os.path.dirname(config.PATHS["metrics"]), exist_ok=True)
    with open(config.PATHS["metrics"], "w") as f:
        f.write("--- News Classification Metrics ---\n")
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report)

    logger.info(f"Evaluation complete. Accuracy: {acc:.2%}")
    logger.info(f"Detailed report saved to {config.PATHS['metrics']}")
    
    return acc

if __name__ == "__main__":
    config.setup_logging()
    evaluate_model()
