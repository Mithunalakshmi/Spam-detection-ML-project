"""Streamlit web app for SMS spam detection."""

import csv
import json
import pickle
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from preprocess import find_suspicious_words, preprocess_text


MODEL_PATH = Path("saved_model.pkl")
VECTORIZER_PATH = Path("vectorizer.pkl")
HISTORY_PATH = Path("history.csv")
EVALUATION_PATH = Path("evaluation_results.json")
CONFUSION_MATRIX_PATH = Path("confusion_matrix.png")


st.set_page_config(page_title="CyberShield Spam Detection", layout="wide")


st.markdown(
    """
    <style>
    :root {
        --bg: #050b0f;
        --panel: #0b141b;
        --panel-2: #101d25;
        --grid: rgba(31, 255, 138, 0.08);
        --green: #39ff88;
        --green-soft: rgba(57, 255, 136, 0.14);
        --red: #ff4b5c;
        --red-soft: rgba(255, 75, 92, 0.14);
        --yellow: #ffd166;
        --yellow-soft: rgba(255, 209, 102, 0.14);
        --text: #e8fff3;
        --muted: #8fb5a3;
        --border: rgba(57, 255, 136, 0.28);
    }

    .stApp {
        color: var(--text);
        background:
            linear-gradient(var(--grid) 1px, transparent 1px),
            linear-gradient(90deg, var(--grid) 1px, transparent 1px),
            radial-gradient(circle at 20% 0%, rgba(57, 255, 136, 0.12), transparent 34%),
            radial-gradient(circle at 80% 12%, rgba(255, 75, 92, 0.08), transparent 28%),
            var(--bg);
        background-size: 36px 36px, 36px 36px, auto, auto, auto;
    }

    h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: var(--green);
        font-family: Consolas, "Courier New", monospace;
        letter-spacing: 0;
    }

    .block-container {
        padding-top: 2rem;
    }

    .cyber-hero {
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1.2rem;
        background: linear-gradient(135deg, rgba(11, 20, 27, 0.94), rgba(8, 16, 20, 0.86));
        box-shadow: 0 0 24px rgba(57, 255, 136, 0.08);
    }

    .cyber-kicker {
        color: var(--muted);
        font-family: Consolas, "Courier New", monospace;
        font-size: 0.92rem;
    }

    .cyber-title {
        color: var(--green);
        font-family: Consolas, "Courier New", monospace;
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0.25rem 0;
    }

    .cyber-subtitle {
        color: #c7f8d9;
        margin: 0;
    }

    .result-box {
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid var(--border);
        background: linear-gradient(180deg, rgba(16, 29, 37, 0.98), rgba(7, 13, 18, 0.98));
        box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.03), 0 0 22px rgba(57, 255, 136, 0.08);
        font-family: Consolas, "Courier New", monospace;
    }

    .terminal-line {
        color: var(--muted);
        font-family: Consolas, "Courier New", monospace;
        margin-bottom: 0.8rem;
    }

    .risk-safe {
        color: var(--green);
        font-weight: 700;
    }
    .risk-suspicious {
        color: var(--yellow);
        font-weight: 700;
    }
    .risk-spam {
        color: var(--red);
        font-weight: 700;
    }

    .keyword-chip {
        display: inline-block;
        margin: 0.15rem 0.25rem 0.15rem 0;
        padding: 0.2rem 0.55rem;
        border: 1px solid rgba(255, 75, 92, 0.55);
        border-radius: 999px;
        color: #ffd6db;
        background: var(--red-soft);
        font-family: Consolas, "Courier New", monospace;
        font-size: 0.9rem;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(57, 255, 136, 0.22);
        border-radius: 8px;
        padding: 0.85rem;
        background: rgba(5, 11, 15, 0.7);
    }

    div[data-testid="stMetricLabel"] p {
        color: var(--muted);
        font-family: Consolas, "Courier New", monospace;
    }

    div[data-testid="stMetricValue"] {
        color: var(--green);
        font-family: Consolas, "Courier New", monospace;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        border-bottom: 1px solid rgba(57, 255, 136, 0.22);
    }

    .stTabs [data-baseweb="tab"] {
        border: 1px solid rgba(57, 255, 136, 0.18);
        border-radius: 8px 8px 0 0;
        color: var(--muted);
        background: rgba(11, 20, 27, 0.72);
        font-family: Consolas, "Courier New", monospace;
    }

    .stTabs [aria-selected="true"] {
        color: var(--green);
        border-color: var(--border);
        background: rgba(57, 255, 136, 0.1);
    }

    .stTextArea textarea, .stTextInput input {
        color: var(--text);
        background: #071017;
        border: 1px solid rgba(57, 255, 136, 0.32);
        font-family: Consolas, "Courier New", monospace;
    }

    .stButton button, .stDownloadButton button {
        border: 1px solid rgba(57, 255, 136, 0.55);
        border-radius: 8px;
        color: var(--green);
        background: rgba(57, 255, 136, 0.08);
        font-family: Consolas, "Courier New", monospace;
    }

    .stButton button:hover, .stDownloadButton button:hover {
        border-color: var(--green);
        color: #041008;
        background: var(--green);
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(57, 255, 136, 0.22);
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_and_vectorizer():
    """Load saved model files once for faster Streamlit predictions."""
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None, None

    with MODEL_PATH.open("rb") as model_file:
        model = pickle.load(model_file)

    with VECTORIZER_PATH.open("rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)

    return model, vectorizer


def get_spam_probability(model, features):
    """Return spam probability using predict_proba."""
    probabilities = model.predict_proba(features)[0]
    return float(probabilities[1])


def get_risk_level(spam_probability):
    """Convert spam probability into a simple risk label."""
    percentage = spam_probability * 100
    if percentage < 40:
        return "Safe", "Secure", "risk-safe"
    if percentage < 70:
        return "Suspicious", "Warning", "risk-suspicious"
    return "Spam", "Critical Threat", "risk-spam"


def predict_message(message, model, vectorizer):
    """Preprocess one message and return prediction details."""
    cleaned_message = preprocess_text(message)
    features = vectorizer.transform([cleaned_message])
    prediction_id = int(model.predict(features)[0])
    spam_probability = get_spam_probability(model, features)
    prediction_label = "Spam" if prediction_id == 1 else "Ham"
    risk_category, risk_label, risk_css_class = get_risk_level(spam_probability)

    return {
        "message": message,
        "cleaned_message": cleaned_message,
        "prediction": prediction_label,
        "spam_probability": round(spam_probability * 100, 2),
        "confidence": round(
            spam_probability * 100 if prediction_id == 1 else (1 - spam_probability) * 100,
            2,
        ),
        "risk_category": risk_category,
        "risk_label": risk_label,
        "risk_css_class": risk_css_class,
        "suspicious_words": find_suspicious_words(message),
    }


def append_history(result):
    """Save one prediction result to history.csv."""
    file_exists = HISTORY_PATH.exists()
    with HISTORY_PATH.open("a", newline="", encoding="utf-8") as history_file:
        writer = csv.DictWriter(
            history_file,
            fieldnames=[
                "timestamp",
                "message",
                "prediction",
                "spam_probability",
                "risk_label",
                "suspicious_words",
            ],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "message": result["message"],
                "prediction": result["prediction"],
                "spam_probability": result["spam_probability"],
                "risk_label": result["risk_label"],
                "suspicious_words": ", ".join(result["suspicious_words"]),
            }
        )


def read_history():
    """Read prediction history if it exists."""
    if HISTORY_PATH.exists():
        return pd.read_csv(HISTORY_PATH)
    return pd.DataFrame(
        columns=[
            "timestamp",
            "message",
            "prediction",
            "spam_probability",
            "risk_label",
            "suspicious_words",
        ]
    )


def load_evaluation_results():
    """Load saved model evaluation details."""
    if EVALUATION_PATH.exists():
        return json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    return None


def display_prediction(result):
    """Show prediction, confidence, risk meter, and suspicious words."""
    st.markdown('<div class="result-box">', unsafe_allow_html=True)
    st.subheader("Message Scan Result")
    st.markdown('<div class="terminal-line">SYSTEM LOG: NLP scan completed. Threat signature analysis ready.</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Spam Alert", result["prediction"])
    col2.metric("Confidence", f"{result['confidence']}%")
    col3.metric("Threat Probability", f"{result['spam_probability']}%")

    st.progress(min(result["spam_probability"] / 100, 1.0))
    st.markdown(
        f"Threat Level: <span class='{result['risk_css_class']}'>{result['risk_label']}</span>",
        unsafe_allow_html=True,
    )

    if result["suspicious_words"]:
        st.write("Suspicious Keywords Detected:")
        chips = "".join(
            f"<span class='keyword-chip'>{word}</span>" for word in result["suspicious_words"]
        )
        st.markdown(chips, unsafe_allow_html=True)
    else:
        st.write("Suspicious Keywords Detected: None")

    st.markdown("</div>", unsafe_allow_html=True)


def extract_messages_from_upload(uploaded_file):
    """Read messages from a CSV or text file uploaded by the user."""
    if uploaded_file is None:
        return []

    file_name = uploaded_file.name.lower()

    if file_name.endswith(".csv"):
        data = pd.read_csv(uploaded_file)
        possible_columns = ["message", "text", "sms", "v2"]
        message_column = next((col for col in possible_columns if col in data.columns), None)

        if message_column is None:
            text_columns = data.select_dtypes(include="object").columns
            if len(text_columns) == 0:
                raise ValueError("CSV file must contain at least one text column.")
            message_column = text_columns[0]

        return data[message_column].dropna().astype(str).tolist()

    content = uploaded_file.read().decode("utf-8", errors="ignore")
    return [line.strip() for line in content.splitlines() if line.strip()]


def show_model_evaluation():
    """Display model comparison metrics and confusion matrix."""
    evaluation = load_evaluation_results()

    st.subheader("Model Evaluation")
    if evaluation is None:
        st.info("Run python model_training.py to generate model evaluation results.")
        return

    st.write(f"Active Defense Model: **{evaluation['best_model']}**")
    metrics_data = []
    for model_name, metrics in evaluation["models"].items():
        metrics_data.append(
            {
                "Model": model_name,
                "Accuracy": round(metrics["accuracy"], 4),
                "Precision": round(metrics["precision"], 4),
                "Recall": round(metrics["recall"], 4),
                "F1-score": round(metrics["f1_score"], 4),
            }
        )

    st.dataframe(pd.DataFrame(metrics_data), use_container_width=True)

    if CONFUSION_MATRIX_PATH.exists():
        st.image(str(CONFUSION_MATRIX_PATH), caption="Confusion Matrix for Best Model")


def main():
    st.markdown(
        """
        <div class="cyber-hero">
            <div class="cyber-kicker">CYBERSHIELD AI SECURITY CONSOLE</div>
            <div class="cyber-title">Spam Detection Threat Scanner</div>
            <p class="cyber-subtitle">
                Scan SMS messages with NLP, TF-IDF, and machine learning to detect spam threats.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model, vectorizer = load_model_and_vectorizer()
    if model is None or vectorizer is None:
        st.error("Model files were not found. Please run: python model_training.py")
        st.stop()

    input_tab, upload_tab, evaluation_tab, history_tab = st.tabs(
        ["Message Scanner", "Batch Scan", "Defense Metrics", "Scan History"]
    )

    with input_tab:
        st.subheader("Manual Message Scan")
        user_message = st.text_area(
            "Message payload",
            height=140,
            placeholder="Type or paste an SMS message here...",
        )

        col1, col2 = st.columns([1, 1])
        predict_clicked = col1.button("Run Threat Scan", type="primary")
        clear_clicked = col2.button("Clear Console")

        if clear_clicked:
            st.rerun()

        if predict_clicked:
            if not user_message.strip():
                st.warning("[!] Please enter a message before running the scan.")
            else:
                result = predict_message(user_message, model, vectorizer)
                append_history(result)
                display_prediction(result)

    with upload_tab:
        st.subheader("Batch Message Scan")
        uploaded_file = st.file_uploader("Upload a CSV or TXT file", type=["csv", "txt"])

        if st.button("Scan Uploaded File", type="primary"):
            try:
                messages = extract_messages_from_upload(uploaded_file)
                if not messages:
                    st.warning("[!] Please upload a file containing at least one message.")
                else:
                    batch_results = []
                    for message in messages:
                        result = predict_message(message, model, vectorizer)
                        append_history(result)
                        batch_results.append(
                            {
                                "Message": message,
                                "Spam Alert": result["prediction"],
                                "Threat Probability": result["spam_probability"],
                                "Threat Level": result["risk_label"],
                                "Suspicious Words": ", ".join(result["suspicious_words"]),
                            }
                        )
                    st.success(f"[OK] Scanned {len(batch_results)} messages.")
                    st.dataframe(pd.DataFrame(batch_results), use_container_width=True)
            except Exception as error:
                st.error(f"[!] Could not process the uploaded file: {error}")

    with evaluation_tab:
        show_model_evaluation()

    with history_tab:
        st.subheader("Scan History")
        history = read_history()

        col1, col2 = st.columns([1, 1])
        if col1.button("Refresh Console"):
            st.rerun()
        if col2.button("Reset Scan History"):
            if HISTORY_PATH.exists():
                HISTORY_PATH.unlink()
            st.success("[OK] Scan history cleared.")
            st.rerun()

        st.dataframe(history, use_container_width=True)

        if HISTORY_PATH.exists():
            st.download_button(
                "Download History CSV",
                data=HISTORY_PATH.read_text(encoding="utf-8"),
                file_name="history.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
