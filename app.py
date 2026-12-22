import string
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))


def preprocess_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)


@st.cache_resource
def train_model():
    df = pd.read_csv("spam.csv")
    df["clean_message"] = df["message"].apply(preprocess_text)
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_message"], df["label_num"],
        test_size=0.2, random_state=42, stratify=df["label_num"],
    )
    vectorizer = TfidfVectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred),
    }
    return model, vectorizer, metrics


model, vectorizer, metrics = train_model()

st.set_page_config(page_title="Spam Detector", page_icon="📩")
st.title("📩 Spam Message Detector")
st.write("Enter a message and the model will classify it as **Spam** or **Ham**.")

message = st.text_area("Your message", height=150)

if st.button("Check"):
    if message.strip() == "":
        st.warning("Please enter a message first.")
    else:
        features = vectorizer.transform([preprocess_text(message)])
        prediction = model.predict(features)[0]
        proba = model.predict_proba(features)[0][prediction]
        if prediction == 1:
            st.error(f"🚨 Spam (confidence {proba:.0%})")
        else:
            st.success(f"✅ Ham - not spam (confidence {proba:.0%})")

st.subheader("Model performance")
cols = st.columns(4)
for col, (name, value) in zip(cols, metrics.items()):
    col.metric(name, f"{value:.2%}")