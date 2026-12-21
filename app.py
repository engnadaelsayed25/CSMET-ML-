
import streamlit as st
import pandas as pd
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Preprocessing function
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)

    words = text.split()

    words = [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]

    return " ".join(words)


# Load dataset
data = pd.read_csv("spam.csv")

# Clean messages
data["clean_message"] = data["message"].apply(preprocess_text)

# Prepare training data
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data["clean_message"])

y = data["label"]

# Train model
model = MultinomialNB()
model.fit(X, y)


# Streamlit interface
st.title("📩 Spam Message Detector")

st.write("Enter a message and let AI classify it.")

message = st.text_area("Write your message here:")

if st.button("Analyze Message"):

    if not message.strip():
        st.warning("Please enter a message.")

    else:
        clean_message = preprocess_text(message)

        if not clean_message.strip():
            st.warning("Please enter a message containing useful words.")

        else:
            message_vector = vectorizer.transform(
                [clean_message]
            )

            prediction = model.predict(message_vector)[0]

            if prediction == "spam":
                st.error("⚠️ This message is SPAM!")

            else:
                st.success("✅ This message is NOT SPAM!")

            probabilities = model.predict_proba(
                message_vector
            )[0]

            st.write("Prediction Confidence:")

            for label, probability in zip(
                model.classes_, probabilities
            ):
                st.write(
                    f"{label}: {probability * 100:.2f}%"
                )
