# News Article Classification Project

## Project Overview
This project builds a machine learning pipeline to classify news articles into different categories (e.g., politics, sports, technology) using the 20 Newsgroups dataset. The pipeline includes data fetching, text preprocessing, feature engineering (TF-IDF), model training (Naive Bayes), and evaluation.

## Dataset Source
The project uses the 20 Newsgroups dataset, which is a collection of approximately 20,000 newsgroup documents, partitioned (nearly) evenly across 20 different newsgroups. It is fetched using `sklearn.datasets.fetch_20newsgroups`.

## Folder Structure
```
news_classification_project/
├── data/
│   ├── raw/            # Original dataset storage
│   └── processed/      # Preprocessed data storage
├── src/
│   ├── data_preprocessing.py   # Data cleaning and loading logic
│   ├── feature_engineering.py  # Text vectorization (TF-IDF)
│   ├── train.py                # Model training logic
│   ├── evaluate.py             # Performance evaluation logic
│   └── config.py               # Shared configuration and logging
├── models/
│   ├── news_classifier.pkl     # Trained model artifact
│   └── tfidf_vectorizer.pkl    # Saved TF-IDF vectorizer
├── results/
│   └── metrics.txt             # Evaluation metrics output
├── requirements.txt            # Project dependencies
├── README.md                   # Project documentation
└── main.py                     # Pipeline entry point
```

## Steps to Run the Project
1. Install dependencies:
   ```bash
   pip install -r news_classification_project/requirements.txt
   ```
2. Run the full pipeline:
   ```bash
   python news_classification_project/main.py
   ```

## Model Used
- **Multinomial Naive Bayes**: Chosen for its efficiency and strong baseline performance in text classification tasks.
- **TF-IDF Vectorizer**: Used to convert text into numerical features, limited to the top 5000 features.

## Final Result Summary
The model's performance metrics are saved in `news_classification_project/results/metrics.txt`.
In my local run, the Naive Bayes model achieves an accuracy of approximately **69.92%**.
