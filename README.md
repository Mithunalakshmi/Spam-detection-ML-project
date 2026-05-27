# AI-Powered Spam Detection System

Beginner-friendly academic mini-project for detecting SMS spam using Python, NLP, Machine Learning, and Streamlit.

## Features

- Manual message prediction
- CSV/TXT file upload prediction
- Spam/Ham classification
- Spam probability and risk meter
- Suspicious keyword highlighting
- Prediction history saved to `history.csv`
- Model comparison for Naive Bayes, Logistic Regression, and SVM
- Evaluation metrics and confusion matrix

## Dataset

Use the SMS Spam Collection Dataset from Kaggle:

https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

Place the dataset file as:

```text
spam.csv
```

The Kaggle dataset usually contains `v1` for labels and `v2` for messages.

## Folder Structure

```text
spam_detection_project/
│
├── app.py
├── model_training.py
├── preprocess.py
├── requirements.txt
├── README.md
├── spam.csv
├── saved_model.pkl
├── vectorizer.pkl
└── history.csv
```

`saved_model.pkl`, `vectorizer.pkl`, `evaluation_results.json`, `confusion_matrix.png`, and `history.csv` are generated after training or using the app.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the machine learning models:

```bash
python model_training.py
```

Run the Streamlit app:

```bash
streamlit run app.py
```

## How It Works

1. The text is converted to lowercase.
2. Punctuation is removed.
3. Text is tokenized into words.
4. Stopwords are removed using NLTK.
5. Words are stemmed using Porter Stemmer.
6. TF-IDF converts cleaned text into numerical features.
7. Naive Bayes, Logistic Regression, and SVM are trained and compared.
8. The best model is selected automatically using F1-score.
9. The Streamlit app loads the saved model and vectorizer for prediction.

## Risk Meter

The app uses the model's spam probability:

- 0-40%: Safe
- 40-70%: Suspicious
- 70-100%: Spam

## Notes

- Keep `spam.csv` in the same folder as the Python files.
- If model files are missing, run `python model_training.py`.
- Uploaded CSV files should contain a message column such as `message`, `text`, `sms`, or `v2`.
