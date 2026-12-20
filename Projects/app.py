import re
import string

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

st.set_page_config(page_title="Spam Detector", page_icon="📧")


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource
def train_model():
    df = pd.read_csv("sms.tsv", sep="\t", header=None, names=["label", "message"])
    df["clean"] = df["message"].apply(clean_text)
    df["target"] = df["label"].map({"ham": 0, "spam": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["target"], test_size=0.2, random_state=42, stratify=df["target"]
    )
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB(alpha=0.1)
    model.fit(X_train_vec, y_train)

    pred = model.predict(X_test_vec)
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1-score": f1_score(y_test, pred),
    }
    return vectorizer, model, metrics


vectorizer, model, metrics = train_model()

st.title("📧 Spam Detector")
st.write("Type a message and the model (Naive Bayes + TF-IDF) will tell you if it looks like **spam** or **ham** (normal).")

message = st.text_area("Message", height=140, placeholder="Congratulations! You won a free prize, click here...")

if st.button("Check", type="primary"):
    if not message.strip():
        st.warning("Please type a message first.")
    else:
        vec = vectorizer.transform([clean_text(message)])
        proba = model.predict_proba(vec)[0]
        is_spam = proba[1] >= 0.5
        if is_spam:
            st.error(f"🚫 Spam  ({proba[1]:.1%} probability)")
        else:
            st.success(f"✅ Not spam (ham)  ({proba[0]:.1%} probability)")
        st.caption("This is the model's estimate, not a guarantee.")

with st.expander("Model performance on the test set"):
    cols = st.columns(4)
    for col, (name, value) in zip(cols, metrics.items()):
        col.metric(name, f"{value:.3f}")
