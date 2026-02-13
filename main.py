import os
import sys
import logging

# Ensure src is in python path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

import config
from data_preprocessing import run_preprocessing_pipeline
from train import train_and_save
from evaluate import evaluate_model

def run_full_pipeline():
    config.setup_logging()
    logger = logging.getLogger("Pipeline")

    print("\n" + "="*50)
    print("      NEWS CLASSIFICATION PIPELINE STARTING")
    print("="*50 + "\n")

    try:
        # Step 1: Data
        logger.info("STAGE 1: Data Preprocessing")
        run_preprocessing_pipeline()

        # Step 2: Training
        logger.info("STAGE 2: Model Training")
        train_and_save()

        # Step 3: Evaluation
        logger.info("STAGE 3: Evaluation")
        accuracy = evaluate_model()

        print("\n" + "="*50)
        print(f"PIPELINE COMPLETE | FINAL ACCURACY: {accuracy:.2%}")
        print("="*50 + "\n")

    except Exception as e:
        logger.error(f"Pipeline failed during execution: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_full_pipeline()
