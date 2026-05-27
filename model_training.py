"""Train and compare spam detection models.

Run this file once before launching the Streamlit app:

    python model_training.py
"""

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC

from preprocess import preprocess_text


DATA_PATH = Path("spam.csv")
MODEL_PATH = Path("saved_model.pkl")
VECTORIZER_PATH = Path("vectorizer.pkl")
EVALUATION_PATH = Path("evaluation_results.json")
CONFUSION_MATRIX_PATH = Path("confusion_matrix.png")
RANDOM_STATE = 42


def load_dataset(csv_path=DATA_PATH):
    """Load the Kaggle SMS Spam Collection dataset."""
    if not Path(csv_path).exists():
        raise FileNotFoundError(
            "spam.csv was not found. Download it from Kaggle and place it in this folder."
        )

    data = pd.read_csv(csv_path, encoding="latin-1")

    if {"v1", "v2"}.issubset(data.columns):
        data = data[["v1", "v2"]].copy()
        data.columns = ["label", "message"]
    elif {"label", "message"}.issubset(data.columns):
        data = data[["label", "message"]].copy()
    else:
        raise ValueError("Dataset must contain v1/v2 columns or label/message columns.")

    data = data.dropna()
    data["label"] = data["label"].str.lower().str.strip()
    data = data[data["label"].isin(["ham", "spam"])]
    data["target"] = data["label"].map({"ham": 0, "spam": 1})
    return data


def evaluate_model(model, x_test, y_test):
    """Return common classification metrics for one model."""
    predictions = model.predict(x_test)
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1_score": f1_score(y_test, predictions),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }


def train_models():
    """Train candidate models and save the best one by F1-score."""
    data = load_dataset()

    print("Preprocessing messages...")
    data["clean_message"] = data["message"].apply(preprocess_text)

    x_train, x_test, y_train, y_test = train_test_split(
        data["clean_message"],
        data["target"],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=data["target"],
    )

    vectorizer = TfidfVectorizer(max_features=5000)
    x_train_features = vectorizer.fit_transform(x_train)
    x_test_features = vectorizer.transform(x_test)

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Support Vector Machine": SVC(kernel="linear", probability=True, random_state=RANDOM_STATE),
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(x_train_features, y_train)
        results[name] = evaluate_model(model, x_test_features, y_test)
        trained_models[name] = model

    best_model_name = max(results, key=lambda name: results[name]["f1_score"])
    best_model = trained_models[best_model_name]

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(best_model, model_file)

    with VECTORIZER_PATH.open("wb") as vectorizer_file:
        pickle.dump(vectorizer, vectorizer_file)

    evaluation_payload = {
        "best_model": best_model_name,
        "models": results,
        "labels": ["Ham", "Spam"],
    }
    EVALUATION_PATH.write_text(json.dumps(evaluation_payload, indent=4), encoding="utf-8")

    save_confusion_matrix(results[best_model_name]["confusion_matrix"], best_model_name)

    print("\nTraining complete.")
    print(f"Best model: {best_model_name}")
    print(f"Accuracy: {results[best_model_name]['accuracy']:.4f}")
    print(f"F1-score: {results[best_model_name]['f1_score']:.4f}")


def save_confusion_matrix(matrix, model_name):
    """Save a confusion matrix image for the best model."""
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_xticks([0, 1], labels=["Ham", "Spam"])
    ax.set_yticks([0, 1], labels=["Ham", "Spam"])

    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            ax.text(column_index, row_index, value, ha="center", va="center", color="black")

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH)
    plt.close()


if __name__ == "__main__":
    train_models()
